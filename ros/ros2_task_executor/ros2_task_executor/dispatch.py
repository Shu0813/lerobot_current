"""指令字串 → 任務規格（spec §6）。

純資料對應，讀 config 的 dispatch 表 + 各家族設定，產出 TaskSpec。
"""

from __future__ import annotations

from dataclasses import dataclass

from .config_loader import AppConfig

PLACEHOLDER_MARK = "<FILL_ME"   # config 內未填的 ACT path 標記


@dataclass
class TaskSpec:
    command: str                # 原始 /task_command 字串
    type: str                   # "act" | "smolvla"
    family: str                 # 機器人家族（= type）
    policy_path: str | None     # ACT：dispatch 的 path；SmolVLA：vla_config 的 path
    instruction: str | None     # SmolVLA：字串本身；ACT：None
    timeout_s: float
    use_current: bool | None    # 電流開關：True=含/False=不含/None=自動偵測
    path_is_placeholder: bool = False


class Dispatcher:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self._table = cfg.dispatch

    def resolve(self, command: str) -> TaskSpec | None:
        """回傳 TaskSpec；未知指令回 None。"""
        entry = self._table.get(command)
        if entry is None:
            return None

        ttype = entry.get("type")
        ex = self.cfg.execution
        timeout = ex.per_task_overrides.get(command, {}).get("timeout_s", ex.default_timeout_s)

        if ttype == "act":
            path = entry.get("path")
            is_placeholder = (path is None) or (PLACEHOLDER_MARK in str(path))
            # 電流開關優先序：每筆 dispatch 的 current > act.default_current > None(自動偵測)
            use_current = entry["current"] if "current" in entry else self.cfg.act_default_current
            return TaskSpec(
                command=command,
                type="act",
                family="act",
                policy_path=path,
                instruction=None,            # ACT 不吃語言輸入
                timeout_s=float(timeout),
                use_current=use_current,
                path_is_placeholder=is_placeholder,
            )
        elif ttype == "smolvla":
            # 電流開關：dispatch 的 current > vla_config 的 current > None(自動偵測)
            use_current = entry["current"] if "current" in entry else self.cfg.vla_family.use_current
            return TaskSpec(
                command=command,
                type="smolvla",
                family="smolvla",
                policy_path=self.cfg.vla_family.policy_path,
                instruction=command,         # 字串本身即語言指令
                timeout_s=float(timeout),
                use_current=use_current,
                path_is_placeholder=False,
            )
        else:
            return None
