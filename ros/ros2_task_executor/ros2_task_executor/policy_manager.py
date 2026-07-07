"""模型管理與 GPU 記憶體策略（spec §8）。

- SmolVLA：以 fp16(best-effort) 常駐 VRAM。
- ACT：啟動時全部載入系統 RAM(CPU)；用到才搬上 GPU，VRAM 同時最多 1 個（MRU-on-GPU，§8.3）。

載入流程（pretrained checkpoint 已含 features + norm 統計，毋需 dataset，比照 async policy_server）：
    get_policy_class(cfg.type).from_pretrained(path) -> make_pre_post_processors(policy.config, ...)
"""

from __future__ import annotations

import glob
import os
import threading
from dataclasses import dataclass
from typing import Any, Callable

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.utils import get_safe_torch_device

LogFn = Callable[[str], None]


@dataclass
class PolicyBundle:
    policy: Any
    preprocessor: Any
    postprocessor: Any
    use_amp: bool
    expected_state_dim: int | None     # 從 config.input_features["observation.state"] 取得
    path: str


def _expected_state_dim(policy_cfg: PreTrainedConfig) -> int | None:
    feats = getattr(policy_cfg, "input_features", None) or {}
    ft = feats.get("observation.state")
    if ft is None:
        return None
    shape = getattr(ft, "shape", None)
    if not shape:
        return None
    return int(shape[0])


def _stats_state_dim(pretrained_path: str) -> int | None:
    """從 preprocessor 的 normalization 統計讀 observation.state 的「真實」維度。

    比 config.json 的 input_features 可靠：部分 checkpoint 的 config.json 與實際 norm 統計不一致
    （例：model-mix-0623 的 config 寫 6，但 norm 統計為 7＝含 gripper.current）。推論時是用
    norm 統計做正規化，維度不符會在前處理直接報錯，故以統計為準。
    """
    try:
        from safetensors import safe_open
    except Exception:  # noqa: BLE001
        return None
    for fn in sorted(glob.glob(os.path.join(pretrained_path, "*preprocessor*.safetensors"))):
        try:
            with safe_open(fn, framework="pt") as f:
                keys = set(f.keys())
                for key in ("observation.state.mean", "observation.state.std", "observation.state.min"):
                    if key in keys:
                        return int(f.get_tensor(key).shape[0])
        except Exception:  # noqa: BLE001
            continue
    return None


class PolicyManager:
    def __init__(self, device_str: str, log: LogFn, log_warn: LogFn | None = None):
        self.device = get_safe_torch_device(device_str)
        self._log = log
        self._warn = log_warn or log
        self._lock = threading.Lock()

        self.smolvla: PolicyBundle | None = None
        # ACT：key = policy path；啟動時全部在 CPU
        self.act_bundles: dict[str, PolicyBundle] = {}
        self.gpu_act_path: str | None = None      # 目前在 GPU 的 ACT path（None=無）

    # ---------- VRAM 量測 ----------
    def _vram_mb(self) -> float:
        if self.device.type != "cuda":
            return 0.0
        return torch.cuda.memory_allocated(self.device) / (1024 ** 2)

    # ---------- 載入單一 bundle ----------
    def _load_bundle(self, path: str, to_cuda: bool, dtype: str | None = None) -> PolicyBundle:
        # pretrained checkpoint 已含 input/output_features 與 normalization 統計，故直接用 policy
        # 類別的 from_pretrained 載入（毋需 dataset/env），比照 async policy_server。
        policy_cfg = PreTrainedConfig.from_pretrained(path)
        policy_cls = get_policy_class(policy_cfg.type)
        policy = policy_cls.from_pretrained(path)
        policy.eval()

        target = self.device if to_cuda else torch.device("cpu")
        policy.to(target)

        # preprocessor 一律以推論 device 建立；ACT 在 CPU 待命時不跑推論，使用時已被搬上 GPU。
        device_override = {"device": self.device.type}
        preprocessor, postprocessor = make_pre_post_processors(
            policy.config,
            pretrained_path=path,
            preprocessor_overrides={"device_processor": device_override},
            postprocessor_overrides={"device_processor": device_override},
        )

        use_amp = bool(getattr(policy.config, "use_amp", False))

        # state 維度以 norm 統計為準（config.json 可能不一致）
        stats_dim = _stats_state_dim(path)
        cfg_dim = _expected_state_dim(policy.config)
        expected_state_dim = stats_dim if stats_dim is not None else cfg_dim
        if stats_dim is not None and cfg_dim is not None and stats_dim != cfg_dim:
            self._warn(
                f"  注意：{path} 的 config.json state={cfg_dim} 與 norm 統計 state={stats_dim} 不一致，"
                f"採用統計值 {stats_dim}（含電流={stats_dim > cfg_dim}）"
            )

        if to_cuda and dtype in ("float16", "fp16", "half"):
            try:
                policy.half()
                use_amp = True   # fp16 權重 + fp32 輸入 → 需 autocast 處理混精度
                self._log(f"  applied fp16 (.half()) to policy at {path}")
            except Exception as e:  # noqa: BLE001
                self._warn(f"  fp16 cast failed ({e}); 退回 fp32")

        return PolicyBundle(
            policy=policy,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            use_amp=use_amp,
            expected_state_dim=expected_state_dim,
            path=path,
        )

    # ---------- 啟動載入 ----------
    def load_smolvla(self, path: str, dtype: str | None) -> None:
        before = self._vram_mb()
        self._log(f"Loading SmolVLA (resident GPU) from {path} ...")
        self.smolvla = self._load_bundle(path, to_cuda=True, dtype=dtype)
        after = self._vram_mb()
        self._log(
            f"SmolVLA ready. state_dim={self.smolvla.expected_state_dim} "
            f"VRAM {before:.0f} -> {after:.0f} MB"
        )

    def preload_act(self, paths: list[str]) -> None:
        """把可用的 ACT 路徑載入 CPU；無效/placeholder 路徑跳過並記 warning。"""
        for path in paths:
            if path in self.act_bundles:
                continue
            try:
                self._log(f"Preloading ACT to RAM(CPU): {path}")
                self.act_bundles[path] = self._load_bundle(path, to_cuda=False)
            except Exception as e:  # noqa: BLE001
                self._warn(f"ACT preload 失敗，將於使用時再試: {path} ({e})")

    # ---------- 取得策略 ----------
    def get_smolvla(self) -> PolicyBundle:
        if self.smolvla is None:
            raise RuntimeError("SmolVLA 尚未載入")
        return self.smolvla

    def get_act(self, path: str) -> PolicyBundle:
        """MRU-on-GPU：把目標 ACT 搬上 GPU（必要時把現有的卸回 RAM）。"""
        with self._lock:
            bundle = self.act_bundles.get(path)
            if bundle is None:
                # 啟動時未成功載入（例如 OOM 或當時路徑無效）→ 此刻嘗試載入到 CPU
                self._log(f"ACT 未在快取，嘗試載入: {path}")
                bundle = self._load_bundle(path, to_cuda=False)
                self.act_bundles[path] = bundle

            if self.gpu_act_path == path:
                return bundle   # 命中，免搬運

            # 卸載當前 GPU 上的 ACT
            if self.gpu_act_path is not None:
                cur = self.act_bundles[self.gpu_act_path]
                before = self._vram_mb()
                cur.policy.to("cpu")
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                self._log(
                    f"ACT 卸回 RAM: {self.gpu_act_path}  VRAM {before:.0f} -> {self._vram_mb():.0f} MB"
                )
                self.gpu_act_path = None

            # 載入目標 ACT 到 GPU（OOM → empty_cache 重試一次）
            before = self._vram_mb()
            try:
                bundle.policy.to(self.device)
            except torch.cuda.OutOfMemoryError:
                self._warn("ACT 上 GPU OOM，empty_cache 後重試一次")
                torch.cuda.empty_cache()
                bundle.policy.to(self.device)
            self.gpu_act_path = path
            self._log(
                f"ACT 載入 GPU: {path}  VRAM {before:.0f} -> {self._vram_mb():.0f} MB"
            )
            return bundle
