#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float32MultiArray
import cv2
import numpy as np
import time

# LeRobot imports
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig
from lerobot.utils.utils import get_safe_torch_device
from lerobot.utils.control_utils import predict_action

class RemotePolicyNode(Node):
    def __init__(self):
        super().__init__('remote_policy_node')
        
        # -----------------------------------------------------------------
        # 請根據您在 4090 電腦上的實際路徑及任務修改以下設定：
        # -----------------------------------------------------------------
        self.POLICY_PATH = "/home/user/lerobot/vla_models/mix-torx-phillips/030000/pretrained_model"
        self.TASK_TEXT = "Pick up the red Phillips screwdriver and put into the box."
        self.ROBOT_TYPE = "so101_follower"
        # -----------------------------------------------------------------
        
        self.get_logger().info("Loading AI Policy on Remote 4090...")
        self.device = get_safe_torch_device("cuda")
        
        policy_cfg = PreTrainedConfig.from_pretrained(self.POLICY_PATH)
        policy_cfg.pretrained_path = self.POLICY_PATH
        
        self.policy = make_policy(policy_cfg)
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=self.POLICY_PATH,
            preprocessor_overrides={"device_processor": {"device": self.device.type}}
        )
        self.policy.eval()
        self.policy.reset() # 初始化時間序列貯列 (temporal queues)
        
        self.use_amp = policy_cfg.use_amp
        
        # ROS 2 Subscriptions (接收來自 Local SO101 的鏡頭與手臂狀態)
        self.sub_cam1 = self.create_subscription(CompressedImage, 'robot/camera1/compressed', self.cam1_cb, 1)
        self.sub_cam2 = self.create_subscription(CompressedImage, 'robot/camera2/compressed', self.cam2_cb, 1)
        self.sub_cam3 = self.create_subscription(CompressedImage, 'robot/camera3/compressed', self.cam3_cb, 1)
        self.sub_state = self.create_subscription(Float32MultiArray, 'robot/state', self.state_cb, 1)
        
        # ROS 2 Publisher (回傳動作指令給 Local SO101)
        self.pub_action = self.create_publisher(Float32MultiArray, 'robot/action', 1)
        
        self.latest_obs = {
            "observation.images.camera1": None,
            "observation.images.camera2": None,
            "observation.images.camera3": None,
            "observation.state": None
        }
        
        # 推論迴圈計時器 (與錄製迴圈相似)
        self.timer = self.create_timer(1.0 / 30.0, self.inference_loop)
        
        self.get_logger().info("Policy loaded efficiently. Waiting for local robot streams...")

    def cam1_cb(self, msg):
        self.latest_obs["observation.images.camera1"] = self.decode_img(msg)

    def cam2_cb(self, msg):
        self.latest_obs["observation.images.camera2"] = self.decode_img(msg)

    def cam3_cb(self, msg):
        self.latest_obs["observation.images.camera3"] = self.decode_img(msg)

    def state_cb(self, msg):
        self.latest_obs["observation.state"] = np.array(msg.data, dtype=np.float32)

    def decode_img(self, msg):
        """將 ROS 傳來的 CompressedImage 壓縮檔轉回 LeRobot 所需的 RGB 矩陣"""
        np_arr = np.frombuffer(msg.data, np.uint8)
        img_cv2 = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) # BGR
        img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB) # 轉回 RGB
        return img_rgb

    def inference_loop(self):
        # 確保所有觀察值都至少收到過一次再來進行推論
        if any(v is None for v in self.latest_obs.values()):
            return
            
        try:
            # predict_action 會自動處理 Policy 的 Chunking 及前處理/後處理
            # 如果是 SmolVLA，它會在內部緩衝 chunk_size 個 action，並逐回圈快速彈出
            action_tensor = predict_action(
                observation=self.latest_obs,
                policy=self.policy,
                device=self.device,
                preprocessor=self.preprocessor,
                postprocessor=self.postprocessor,
                use_amp=self.use_amp,
                task=self.TASK_TEXT,
                robot_type=self.ROBOT_TYPE
            )
            
            # 轉換回 1D NumPy 陣列準備透過 ROS 傳送
            action_np = action_tensor.squeeze().cpu().numpy()
            
            act_msg = Float32MultiArray()
            act_msg.data = [float(x) for x in action_np]
            self.pub_action.publish(act_msg)
            
        except Exception as e:
            self.get_logger().error(f"Inference error: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = RemotePolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
