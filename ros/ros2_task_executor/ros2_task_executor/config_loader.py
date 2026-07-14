"""設定載入與解析（spec §11）。

讀取主設定 config.yaml，並解析 vla_config / act_config 兩份家族設定。
回傳純資料結構（dataclass / dict），不依賴 ROS 或 LeRobot，方便單元測試。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import yaml


@dataclass
class CameraSpec:
    key: str
    type: str
    index_or_path: str
    width: int
    height: int
    fps: int
    fourcc: str | None = None


@dataclass
class FamilyConfig:
    """單一機器人家族（act / smolvla）的設定。"""

    family: str                       # "act" | "smolvla"
    robot_type: str
    port: str
    robot_id: str | None
    cameras: list[CameraSpec]
    fps: int
    top_image_camera_key: str
    # 電流訊號開關：True=併入 observation.state；False=排除；None=依 policy 期望維度自動偵測。
    use_current: bool | None = None
    # 僅 smolvla 有 policy（單一常駐模型）
    policy_path: str | None = None
    policy_dtype: str | None = None
    policy_resident: bool = True


@dataclass
class ExecutionConfig:
    default_timeout_s: float = 30.0
    control_fps: int = 30
    early_completion: bool = True
    gripper_joint_index: int = 5
    gripper_open_threshold: float | None = None
    gripper_closed_threshold: float | None = None
    home_pose: list[float] | None = None
    home_tolerance: float | list[float] = 0.05
    exclude_gripper: bool = True
    home_check_joint_indices: list[int] | None = None
    # 每次任務開始前先把手臂送回原點（home_pose）再執行
    return_home_before_task: bool = False
    return_home_duration_s: float = 3.0
    per_task_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class RosConfig:
    task_command_topic: str = "/task_command"
    top_image_topic: str = "/Top_image"
    task_state_topic: str = "/task_state"
    top_image_period_s: float = 10.0
    top_image_msg_type: str = "compressed"   # compressed | raw
    top_image_frame_id: str = "top_camera"
    top_image_jpeg_quality: int = 80


@dataclass
class AppConfig:
    ros: RosConfig
    execution: ExecutionConfig
    device: str
    default_robot_family: str
    dispatch: dict[str, dict[str, Any]]
    act_family: FamilyConfig
    vla_family: FamilyConfig
    act_preload_to_ram: bool = True
    # ACT 家族的電流預設（每筆 dispatch 的 current 可覆寫；None=自動偵測）
    act_default_current: bool | None = None


def _parse_cameras(cams: dict[str, dict]) -> list[CameraSpec]:
    out = []
    for key, c in (cams or {}).items():
        out.append(
            CameraSpec(
                key=key,
                type=c.get("type", "opencv"),
                index_or_path=str(c["index_or_path"]),
                width=int(c["width"]),
                height=int(c["height"]),
                fps=int(c["fps"]),
                fourcc=c.get("fourcc"),
            )
        )
    return out


def _load_family(path: str, family: str) -> FamilyConfig:
    with open(path) as f:
        d = yaml.safe_load(f)
    robot = d["robot"]
    policy = d.get("policy") or {}
    return FamilyConfig(
        family=family,
        robot_type=robot.get("type", "so101_follower"),
        port=robot["port"],
        robot_id=robot.get("id"),
        cameras=_parse_cameras(robot.get("cameras", {})),
        fps=int(d.get("fps", 30)),
        top_image_camera_key=d["top_image_camera_key"],
        use_current=robot.get("current"),
        policy_path=policy.get("path"),
        policy_dtype=policy.get("dtype"),
        policy_resident=bool(policy.get("resident", True)),
    )


def load_config(main_path: str) -> AppConfig:
    """載入主設定與兩份家族設定，回傳 AppConfig。"""
    main_path = os.path.abspath(main_path)
    base_dir = os.path.dirname(main_path)
    with open(main_path) as f:
        m = yaml.safe_load(f)

    def _resolve(p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(base_dir, p)

    ros_d = m.get("ros", {})
    ros = RosConfig(
        task_command_topic=ros_d.get("task_command_topic", "/task_command"),
        top_image_topic=ros_d.get("top_image_topic", "/Top_image"),
        task_state_topic=ros_d.get("task_state_topic", "/task_state"),
        top_image_period_s=float(ros_d.get("top_image_period_s", 10.0)),
        top_image_msg_type=ros_d.get("top_image_msg_type", "compressed"),
        top_image_frame_id=ros_d.get("top_image_frame_id", "top_camera"),
        top_image_jpeg_quality=int(ros_d.get("top_image_jpeg_quality", 80)),
    )

    ex_d = m.get("execution", {})
    execution = ExecutionConfig(
        default_timeout_s=float(ex_d.get("default_timeout_s", 30.0)),
        control_fps=int(ex_d.get("control_fps", 30)),
        early_completion=bool(ex_d.get("early_completion", True)),
        gripper_joint_index=int(ex_d.get("gripper_joint_index", 5)),
        gripper_open_threshold=ex_d.get("gripper_open_threshold"),
        gripper_closed_threshold=ex_d.get("gripper_closed_threshold"),
        home_pose=ex_d.get("home_pose"),
        home_tolerance=ex_d.get("home_tolerance", 0.05),
        exclude_gripper=bool(ex_d.get("exclude_gripper", True)),
        home_check_joint_indices=ex_d.get("home_check_joint_indices"),
        return_home_before_task=bool(ex_d.get("return_home_before_task", False)),
        return_home_duration_s=float(ex_d.get("return_home_duration_s", 3.0)),
        per_task_overrides=ex_d.get("per_task_overrides", {}) or {},
    )

    cfg_paths = m.get("configs", {})
    act_family = _load_family(_resolve(cfg_paths["act_config"]), "act")
    vla_family = _load_family(_resolve(cfg_paths["vla_config"]), "smolvla")

    return AppConfig(
        ros=ros,
        execution=execution,
        device=m.get("device", "cuda"),
        default_robot_family=m.get("default_robot_family", "smolvla"),
        dispatch=m.get("dispatch", {}) or {},
        act_family=act_family,
        vla_family=vla_family,
        act_preload_to_ram=bool(m.get("act", {}).get("preload_to_ram", True)),
        act_default_current=m.get("act", {}).get("default_current"),
    )
