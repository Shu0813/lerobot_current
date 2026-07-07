#!/usr/bin/env python3
"""ROS 2 Task Executor / Policy Runner（spec 主節點）。

職責（§2、§10、§12）：
- 訂閱 /task_command（single-flight）、發布 /Top_image（10s + 完成時補發）、/task_state。
- 載入 SmolVLA 常駐 GPU、ACT MRU；依家族連線/重連 robot。
- worker thread 跑 record-evaluate 迴圈，比照 lerobot record（predict_action）。

可直接執行（適合 conda lerobot 或 system venv，只要同一直譯器能 import rclpy + lerobot）：
    python3 -m ros2_task_executor.executor_node --config <path/to/config.yaml>
或經 colcon 安裝後：
    ros2 run ros2_task_executor executor_node --ros-args -p config:=<path>
"""

from __future__ import annotations

import argparse
import os
import queue
import threading
import time

import rclpy
import torch
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String

from lerobot.utils.control_utils import predict_action

from . import robot_io
from .config_loader import AppConfig, load_config
from .dispatch import Dispatcher
from .image_pub import TopImagePublisher
from .policy_manager import PolicyManager

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "config.yaml")


class TaskExecutorNode(Node):
    def __init__(self, config_path: str):
        super().__init__("task_executor")
        self.cfg: AppConfig = load_config(config_path)
        self.get_logger().info(f"設定載入完成：{config_path}")

        self.dispatcher = Dispatcher(self.cfg)

        # ---- 鎖與共享狀態（§10）----
        self._busy_lock = threading.Lock()
        self._busy = False                            # 目前是否有任務在執行（供 timer 判斷）
        self._task_queue: queue.Queue = queue.Queue()  # 待執行指令 FIFO 佇列（依序執行，不丟棄）
        self._robot_lock = threading.Lock()          # 保護所有 robot I/O
        self._state_lock = threading.Lock()          # 保護 top 影像快取與發布時間
        self._pub_lock = threading.Lock()            # publish 跨執行緒序列化
        self._latest_top = None                       # 最新俯視影格（numpy RGB）
        self._last_top_pub_t = 0.0
        self._stop_requested = threading.Event()
        self._home_state = None                       # 啟動時擷取的 state 向量（原點）

        # ---- Publisher / Subscriber（§5）----
        ros = self.cfg.ros
        state_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,   # 晚加入的 MCP 也能取得最新狀態
        )
        cmd_qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)  # 容納連續指令爆量
        img_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)

        self._state_pub = self.create_publisher(String, ros.task_state_topic, state_qos)
        ImgMsg = CompressedImage if ros.top_image_msg_type == "compressed" else Image
        self._img_pub = self.create_publisher(ImgMsg, ros.top_image_topic, img_qos)
        self._top_publisher = TopImagePublisher(
            self._img_pub, ros.top_image_msg_type, ros.top_image_frame_id,
            ros.top_image_jpeg_quality, self.get_clock(),
        )

        sub_group = MutuallyExclusiveCallbackGroup()
        timer_group = MutuallyExclusiveCallbackGroup()
        self.create_subscription(
            String, ros.task_command_topic, self._on_command, cmd_qos, callback_group=sub_group
        )
        # 1s 心跳 timer，依 top_image_period_s 閘控發布（可在完成時被 worker 重設）
        self.create_timer(1.0, self._on_top_timer, callback_group=timer_group)

        # ---- 模型與機器人 ----
        self.pm = PolicyManager(
            self.cfg.device, self.get_logger().info, self.get_logger().warning
        )
        self._startup()

        # ---- 單一 worker thread：依序消化佇列（single-flight 但不丟棄）----
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()
        self.get_logger().info("ready")

    # ------------------------------------------------------------------ 啟動
    def _startup(self):
        # 1) SmolVLA 常駐 GPU
        vla = self.cfg.vla_family
        if vla.policy_path:
            self.pm.load_smolvla(vla.policy_path, vla.policy_dtype)
        else:
            self.get_logger().warning("vla_config 未提供 policy.path，SmolVLA 任務將無法執行")

        # 2) ACT 預載到 RAM（跳過 placeholder/無效路徑）
        if self.cfg.act_preload_to_ram:
            act_paths = []
            for cmd, entry in self.cfg.dispatch.items():
                if entry.get("type") == "act":
                    spec = self.dispatcher.resolve(cmd)
                    if spec and not spec.path_is_placeholder and spec.policy_path:
                        act_paths.append(spec.policy_path)
            self.pm.preload_act(sorted(set(act_paths)))

        # 3) 依 default_robot_family 連線 robot
        self.robot_mgr = robot_io.RobotManager(
            self.cfg.act_family, self.cfg.vla_family,
            self.get_logger().info, self.get_logger().warning,
        )
        self.robot_mgr.ensure_family(self.cfg.default_robot_family)

        # 4) 擷取原點（你指定：啟動時 follower 手臂位置即原點）
        try:
            raw = self.robot_mgr.get_observation()
            names = robot_io.pos_state_names(self.robot_mgr.robot)  # 僅 .pos（原點不含電流）
            import numpy as np
            self._home_state = np.array([float(raw[n]) for n in names], dtype=np.float32)
            self.get_logger().info(f"原點 home_state 擷取完成：{np.round(self._home_state, 2).tolist()}")
            self._cache_top_from_raw(raw)
        except Exception as e:  # noqa: BLE001
            self.get_logger().warning(f"啟動擷取 home/影像失敗（稍後重試）：{e}")

        # early-completion 啟用狀態提示
        tracker = robot_io.make_completion_tracker(self.cfg.execution, self._home_state)
        if not tracker.enabled:
            self.get_logger().warning(
                "提早完成判定未啟用（缺 home_pose 或夾爪門檻）→ 僅以逾時結束。"
                "請於 config.execution 填 gripper_open/closed_threshold。"
            )
        else:
            self.get_logger().info(
                f"提早完成判定啟用：home check indices={tracker.check_indices}, "
                f"tol={tracker.tolerance.tolist()}, gripper open/closed="
                f"{self.cfg.execution.gripper_open_threshold}/{self.cfg.execution.gripper_closed_threshold}"
            )

    # ------------------------------------------------------------- task_state
    def _publish_state(self, value: str):
        with self._pub_lock:
            self._state_pub.publish(String(data=value))
        self.get_logger().info(f"/task_state -> {value}")

    # ------------------------------------------------------- 指令訂閱（排入佇列，依序執行）
    def _on_command(self, msg: String):
        command = msg.data
        spec = self.dispatcher.resolve(command)
        if spec is None:
            # 未知指令仍直接拒絕，不排入佇列
            self.get_logger().warning(f"未知指令，丟棄：{command!r}")
            self._publish_state("rejected")
            return

        self._task_queue.put(spec)
        pending = self._task_queue.qsize()
        with self._busy_lock:
            running = self._busy
        if running or pending > 1:
            self.get_logger().info(f"指令排入佇列（待處理 {pending} 個）：{command!r}")
        else:
            self.get_logger().info(f"指令排入佇列，即將執行：{command!r}")

    # ------------------------------------------------------- worker：依序消化佇列
    def _worker_loop(self):
        while not self._stop_requested.is_set():
            try:
                spec = self._task_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            with self._busy_lock:
                self._busy = True
            try:
                self.get_logger().info(
                    f"開始執行：{spec.command!r} (type={spec.type})，佇列剩 {self._task_queue.qsize()} 個"
                )
                self._run_task(spec)
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f"worker 迴圈例外：{e}")
            finally:
                with self._busy_lock:
                    self._busy = False
                self._task_queue.task_done()

    # ------------------------------------------------------------- top 影像
    def _cache_top_from_raw(self, raw_obs: dict):
        key = self.robot_mgr.top_camera_key
        frame = raw_obs.get(key)
        if frame is not None:
            with self._state_lock:
                self._latest_top = frame

    def _publish_top_now(self, frame=None):
        """立即發布一張俯視影像並重設發布計時。"""
        if frame is None:
            with self._state_lock:
                frame = self._latest_top
        if frame is None:
            return
        if self._top_publisher.publish(frame):
            with self._state_lock:
                self._last_top_pub_t = time.monotonic()

    def _on_top_timer(self):
        """每秒檢查，依 top_image_period_s 閘控（idle 抓新影格，busy 發快取）。"""
        period = self.cfg.ros.top_image_period_s
        with self._state_lock:
            due = (time.monotonic() - self._last_top_pub_t) >= period
        if not due:
            return

        with self._busy_lock:
            busy = self._busy
        if busy:
            self._publish_top_now()   # 發 worker 寫入的快取，不開相機
            return

        # idle：取鎖讀一張新影格
        with self._robot_lock:
            try:
                raw = self.robot_mgr.get_observation()
            except Exception as e:  # noqa: BLE001
                self.get_logger().warning(f"idle 讀取俯視影像失敗：{e}")
                return
        self._cache_top_from_raw(raw)
        self._publish_top_now(raw.get(self.robot_mgr.top_camera_key))

    # ------------------------------------------------------------- 回原點
    def _go_home(self, robot):
        """任務開始前，送 home_pose 把手臂移回原點（位置控制，持續送一小段時間讓它到位）。"""
        if self._home_state is None:
            self.get_logger().warning("無 home_state，略過回原點")
            return
        keys = list(robot.action_features.keys())
        if len(keys) != len(self._home_state):
            self.get_logger().warning(
                f"action 維度({len(keys)}) 與 home_state({len(self._home_state)}) 不符，略過回原點"
            )
            return
        home_action = {k: float(v) for k, v in zip(keys, self._home_state)}
        dur = self.cfg.execution.return_home_duration_s
        period = 1.0 / self.cfg.execution.control_fps
        self.get_logger().info(
            f"回原點中（{dur:.1f}s）→ {[round(float(v), 1) for v in self._home_state]}"
        )
        t0 = time.monotonic()
        while time.monotonic() - t0 < dur and not self._stop_requested.is_set():
            with self._robot_lock:
                robot.send_action(home_action)
            time.sleep(period)

    # ------------------------------------------------------------- 任務執行
    def _run_task(self, spec):
        import numpy as np
        reason = "timeout"
        try:
            self._publish_state("running")

            if spec.type == "act" and spec.path_is_placeholder:
                raise RuntimeError(f"ACT 路徑未填（placeholder）：{spec.command!r}，請在 config.dispatch 填入實際路徑")

            # 切換/確保家族連線（§7.3）
            with self._robot_lock:
                self.robot_mgr.ensure_family(spec.family)
                robot = self.robot_mgr.robot

            # 取得策略（SmolVLA 常駐；ACT MRU 上 GPU）
            if spec.type == "smolvla":
                bundle = self.pm.get_smolvla()
                task_text = spec.instruction
            else:
                bundle = self.pm.get_act(spec.policy_path)
                task_text = None

            state_names = robot_io.select_state_names(
                robot, bundle.expected_state_dim, spec.use_current
            )
            has_current = any(not n.endswith(".pos") for n in state_names)
            src = "switch" if spec.use_current is not None else "auto"
            self.get_logger().info(
                f"observation.state 維度={len(state_names)} 含電流={has_current} (current={src}) "
                f"names={state_names}"
            )
            # 與 policy 期望維度核對：不符會在推論時報錯，先警告
            if bundle.expected_state_dim is not None and len(state_names) != bundle.expected_state_dim:
                self.get_logger().error(
                    f"state 維度不符！本任務建出 {len(state_names)} 維，但 policy 期望 "
                    f"{bundle.expected_state_dim} 維。請檢查該指令的 current 開關設定。"
                )
            tracker = robot_io.make_completion_tracker(self.cfg.execution, self._home_state)

            bundle.policy.reset()        # 重置 action chunk 佇列（§9.3）
            bundle.preprocessor.reset()
            bundle.postprocessor.reset()

            # 任務開始前先把手臂送回原點（不計入任務逾時）
            if self.cfg.execution.return_home_before_task:
                self._go_home(robot)

            period = 1.0 / self.cfg.execution.control_fps
            top_key = self.robot_mgr.top_camera_key
            start = time.monotonic()
            n_steps = 0
            g_min, g_max = float("inf"), float("-inf")   # 診斷：夾爪值範圍
            last_state = None
            log_every = max(1, self.cfg.execution.control_fps)  # 約每秒一次診斷

            while not self._stop_requested.is_set():
                loop_t = time.monotonic()
                elapsed = loop_t - start
                if elapsed > spec.timeout_s:
                    reason = "timeout"
                    break

                with self._robot_lock:
                    raw = robot.get_observation()
                frame, state = robot_io.build_obs_frame(robot, raw, state_names)

                # 更新 /Top_image 快取（§10）
                top_frame = raw.get(top_key)
                if top_frame is not None:
                    with self._state_lock:
                        self._latest_top = top_frame

                # 比照 record evaluate：重用 LeRobot 前處理/normalize/select_action
                action = predict_action(
                    observation=frame,
                    policy=bundle.policy,
                    device=self.pm.device,
                    preprocessor=bundle.preprocessor,
                    postprocessor=bundle.postprocessor,
                    use_amp=bundle.use_amp,
                    task=task_text,
                    robot_type=robot.robot_type,
                )
                action_np = action.squeeze().cpu().numpy()
                action_dict = {k: float(v) for k, v in zip(robot.action_features.keys(), action_np)}
                with self._robot_lock:
                    robot.send_action(action_dict)
                n_steps += 1

                # 夾爪開→合循環 + 手臂回原點（§9.2）
                tracker.update_gripper(state)
                last_state = state
                gval = tracker.gripper_value(state)
                g_min, g_max = min(g_min, gval), max(g_max, gval)
                if n_steps % log_every == 0:
                    self.get_logger().info(
                        f"[診斷] gripper={gval:.1f} (grip={tracker.grip_state} cycled={tracker.gripper_cycled}) "
                        f"arm偏差={tracker.arm_max_dev(state):.1f}度/容差{self.cfg.execution.home_tolerance} "
                        f"at_home={tracker.arm_at_home(state)}"
                    )
                if tracker.is_early_done(state):
                    reason = "home"
                    break

                # 維持控制頻率
                dt = time.monotonic() - loop_t
                if dt < period:
                    time.sleep(period - dt)

            # 完成：立即補發一次 /Top_image，並發 done（§9.1）
            self._publish_top_now()
            dur = time.monotonic() - start
            self.get_logger().info(
                f"任務結束 reason={reason} steps={n_steps} 耗時={dur:.1f}s cmd={spec.command!r}"
            )
            # 完成判定診斷：reason=timeout 時可看出是哪個條件沒成立（拿來調門檻/容差）
            if not tracker.enabled:
                self.get_logger().info("[完成判定] early_completion 未啟用（缺 home 或夾爪門檻）→ 只用逾時")
            elif last_state is not None:
                ex = self.cfg.execution
                self.get_logger().info(
                    f"[完成判定] gripper_cycled={tracker.gripper_cycled} "
                    f"gripper範圍=[{g_min:.1f},{g_max:.1f}]（門檻 open≥{ex.gripper_open_threshold} "
                    f"close≤{ex.gripper_closed_threshold}） | arm_at_home={tracker.arm_at_home(last_state)} "
                    f"arm最大偏差={tracker.arm_max_dev(last_state):.1f}度（容差{ex.home_tolerance}）"
                )
            self._publish_state("done")

        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f"任務執行例外：{e}")
            self._publish_state("error")
        # 註：busy 旗標由 _worker_loop 統一管理（finally）

    # ------------------------------------------------------------- 關閉（§12）
    def shutdown(self):
        self.get_logger().info("關閉中：通知 worker 停止…")
        self._stop_requested.set()
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.join(timeout=2.0)
        try:
            self.robot_mgr.disconnect()
        except Exception:  # noqa: BLE001
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="主設定 config.yaml 路徑")
    # 容忍 ros2 launch 注入的參數
    args, _ = parser.parse_known_args(argv)

    rclpy.init(args=argv)
    node = TaskExecutorNode(args.config)
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
