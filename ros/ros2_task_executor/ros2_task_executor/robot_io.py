"""LeRobot robot 封裝（spec §7）+ 觀測組裝 + 完成條件判定（spec §9.2）。

- 單一連線、依當前任務家族建構、切換家族時重連（§7.3）。
- 觀測組裝：把 robot.get_observation() 的扁平輸出組成 record-evaluate 的
  {observation.state, observation.images.*}；observation.state 維度依各 policy 的
  input_features 自動裁切（本專案兩家族皆為 6 → 自動排除 gripper.current）。
- 完成判定：夾爪開→合循環（遲滯雙門檻）+ 手臂回原點（只比手臂關節）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots import make_robot_from_config
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig

from .config_loader import ExecutionConfig, FamilyConfig

LogFn = Callable[[str], None]


# ----------------------------------------------------------------------------
# Robot 連線管理
# ----------------------------------------------------------------------------
def _build_robot(fam: FamilyConfig):
    cameras = {}
    for cam in fam.cameras:
        kwargs = dict(index_or_path=cam.index_or_path, width=cam.width, height=cam.height, fps=cam.fps)
        if cam.fourcc:
            kwargs["fourcc"] = cam.fourcc
        cameras[cam.key] = OpenCVCameraConfig(**kwargs)

    robot_cfg = SO101FollowerConfig(
        port=fam.port,
        id=fam.robot_id,
        cameras=cameras,
    )
    return make_robot_from_config(robot_cfg)


class RobotManager:
    """維護單一機器人連線；切換家族時重連（§7.3）。"""

    def __init__(self, act_fam: FamilyConfig, vla_fam: FamilyConfig, log: LogFn, warn: LogFn | None = None):
        self._families = {"act": act_fam, "smolvla": vla_fam}
        self._log = log
        self._warn = warn or log
        self.robot = None
        self.current_family: str | None = None

    def family_cfg(self, family: str) -> FamilyConfig:
        return self._families[family]

    def ensure_family(self, family: str):
        """確保已連線到指定家族；不同則斷開重連。回傳 robot。"""
        if self.current_family == family and self.robot is not None and self.robot.is_connected:
            return self.robot

        if self.robot is not None:
            self._log(f"切換家族 {self.current_family} -> {family}，斷開重連 robot")
            try:
                self.robot.disconnect()
            except Exception as e:  # noqa: BLE001
                self._warn(f"舊 robot disconnect 失敗（忽略）: {e}")
            self.robot = None
            self.current_family = None

        fam = self._families[family]
        self._log(f"連線 robot 家族={family} port={fam.port} cameras={[c.key for c in fam.cameras]}")
        self.robot = _build_robot(fam)
        self.robot.connect()
        self.current_family = family
        return self.robot

    @property
    def top_camera_key(self) -> str:
        return self._families[self.current_family].top_image_camera_key

    def get_observation(self) -> dict[str, Any]:
        return self.robot.get_observation()

    def disconnect(self):
        if self.robot is not None:
            try:
                self.robot.disconnect()
            except Exception as e:  # noqa: BLE001
                self._warn(f"disconnect 失敗（忽略）: {e}")
            self.robot = None
            self.current_family = None


# ----------------------------------------------------------------------------
# 觀測組裝（record-evaluate framing）
# ----------------------------------------------------------------------------
def _pos_names(robot) -> list[str]:
    """手臂/夾爪位置 key（.pos），依 motor 順序：shoulder_pan..gripper。"""
    return [k for k, v in robot.observation_features.items()
            if not isinstance(v, tuple) and k.endswith(".pos")]


def _current_names(robot) -> list[str]:
    """非影像、非 .pos 的 float key（即 gripper.current）。"""
    return [k for k, v in robot.observation_features.items()
            if not isinstance(v, tuple) and not k.endswith(".pos")]


def pos_state_names(robot) -> list[str]:
    """僅 .pos（不含電流）；供原點擷取與回原點判定。"""
    return _pos_names(robot)


def select_state_names(robot, expected_state_dim: int | None, use_current: bool | None = None) -> list[str]:
    """決定 observation.state 的 key 清單（順序：6 個 .pos 後接 gripper.current）。

    use_current:
        True  → 含 gripper.current（state 7 維）
        False → 不含（state 6 維）
        None  → 依 policy 的 expected_state_dim 自動偵測（缺則退回僅 .pos）
    """
    pos = _pos_names(robot)
    cur = _current_names(robot)
    if use_current is True:
        return pos + cur
    if use_current is False:
        return pos
    cand = pos + cur                       # 自動偵測
    return cand[:expected_state_dim] if expected_state_dim else pos


def build_obs_frame(robot, raw_obs: dict, state_names: list[str]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """組出 predict_action 需要的 frame，並回傳 state 向量（供完成判定）。

    frame = {observation.state, observation.images.<cam>...}
    （normalization/permute 由 predict_action 的 preprocessor 處理，這裡不做正規化。）
    """
    state = np.array([float(raw_obs[n]) for n in state_names], dtype=np.float32)
    frame: dict[str, np.ndarray] = {"observation.state": state}
    for k, v in robot.observation_features.items():
        if isinstance(v, tuple):   # 相機
            frame[f"observation.images.{k}"] = raw_obs[k]
    return frame, state


# ----------------------------------------------------------------------------
# 完成條件判定（spec §9.2）
# ----------------------------------------------------------------------------
@dataclass
class CompletionTracker:
    ex: ExecutionConfig
    home_pose: np.ndarray | None          # 手臂關節向量（已依 check_indices 取出），可為 None
    check_indices: list[int]              # state 中要比對的手臂關節索引
    tolerance: np.ndarray                 # 與 check_indices 對齊
    enabled: bool                         # early-completion 是否啟用（缺 home/門檻則 False）

    # 內部狀態
    grip_state: str = "closed"            # 起點假設夾爪閉合
    gripper_cycled: bool = False

    def update_gripper(self, state: np.ndarray) -> None:
        idx = self.ex.gripper_joint_index
        if idx >= len(state):
            return
        g = float(state[idx])
        op = self.ex.gripper_open_threshold
        cl = self.ex.gripper_closed_threshold
        if op is None or cl is None:
            return
        if self.grip_state == "closed" and g >= op:
            self.grip_state = "open"
        elif self.grip_state == "open" and g <= cl:
            self.grip_state = "closed"
            self.gripper_cycled = True   # 完成一次開→合循環，且已回閉合

    def arm_at_home(self, state: np.ndarray) -> bool:
        if self.home_pose is None:
            return False
        cur = np.array([state[i] for i in self.check_indices], dtype=np.float32)
        return bool(np.all(np.abs(cur - self.home_pose) <= self.tolerance))

    # ---- 診斷用 ----
    def gripper_value(self, state: np.ndarray) -> float:
        idx = self.ex.gripper_joint_index
        return float(state[idx]) if idx < len(state) else float("nan")

    def arm_max_dev(self, state: np.ndarray) -> float:
        """手臂關節相對 home 的最大絕對偏差（None home 時回 nan）。"""
        if self.home_pose is None:
            return float("nan")
        cur = np.array([state[i] for i in self.check_indices], dtype=np.float32)
        return float(np.max(np.abs(cur - self.home_pose)))

    def is_early_done(self, state: np.ndarray) -> bool:
        if not self.enabled:
            return False
        return self.gripper_cycled and self.arm_at_home(state)


def make_completion_tracker(ex: ExecutionConfig, home_state: np.ndarray | None) -> CompletionTracker:
    """依設定建立 tracker。home_state 為啟動時擷取的完整 state 向量（或 None）。

    home_pose 來源：config.home_pose 優先；否則用 home_state（你指定的「啟動位置即原點」）。
    """
    # 決定要比對的手臂關節索引
    if ex.home_check_joint_indices is not None:
        check_indices = list(ex.home_check_joint_indices)
    elif ex.exclude_gripper:
        # 排除夾爪（gripper.pos 在 gripper_joint_index）；state 已不含 gripper.current
        n = len(home_state) if home_state is not None else (ex.gripper_joint_index + 1)
        check_indices = [i for i in range(n) if i != ex.gripper_joint_index]
    else:
        check_indices = list(range(len(home_state))) if home_state is not None else []

    # home_pose
    home_vec = None
    if ex.home_pose:
        full = np.array(ex.home_pose, dtype=np.float32)
        home_vec = np.array([full[i] for i in check_indices], dtype=np.float32)
    elif home_state is not None:
        home_vec = np.array([home_state[i] for i in check_indices], dtype=np.float32)

    # tolerance 對齊 check_indices
    tol_cfg = ex.home_tolerance
    if isinstance(tol_cfg, (list, tuple)):
        full_tol = np.array(tol_cfg, dtype=np.float32)
        tolerance = np.array([full_tol[i] for i in check_indices], dtype=np.float32)
    else:
        tolerance = np.full(len(check_indices), float(tol_cfg), dtype=np.float32)

    has_thresholds = ex.gripper_open_threshold is not None and ex.gripper_closed_threshold is not None
    enabled = bool(ex.early_completion and home_vec is not None and has_thresholds)

    return CompletionTracker(
        ex=ex,
        home_pose=home_vec,
        check_indices=check_indices,
        tolerance=tolerance,
        enabled=enabled,
    )
