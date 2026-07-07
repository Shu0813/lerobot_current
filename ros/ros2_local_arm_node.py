#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float32MultiArray
import cv2
import numpy as np

# LeRobot imports
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots import make_robot_from_config

class LocalArmNode(Node):
    def __init__(self):
        super().__init__('local_arm_node')
        self.get_logger().info("Initializing LeRobot SO101 Follower Arm...")

        cameras_cfg = {
            "camera1": OpenCVCameraConfig(index_or_path="/dev/video4", width=640, height=480, fps=60, fourcc="MJPG"),
            "camera2": OpenCVCameraConfig(index_or_path="/dev/video0", width=640, height=480, fps=60, fourcc="MJPG"),
            "camera3": OpenCVCameraConfig(index_or_path="/dev/video2", width=640, height=480, fps=60, fourcc="MJPG"),
        }
        robot_config = SO101FollowerConfig(
            port="/dev/ttyACM0",
            id="my_awesome_follower_arm",
            cameras=cameras_cfg
        )

        self.robot = make_robot_from_config(robot_config)
        self.robot.connect()
        self.get_logger().info("Robot connected successfully.")
        
        self.action_keys = list(self.robot.action_features.keys())
        
        # ROS 2 Publishers (sending observation to 4090)
        self.pub_cam1 = self.create_publisher(CompressedImage, 'robot/camera1/compressed', 1)
        self.pub_cam2 = self.create_publisher(CompressedImage, 'robot/camera2/compressed', 1)
        self.pub_cam3 = self.create_publisher(CompressedImage, 'robot/camera3/compressed', 1)
        self.pub_state = self.create_publisher(Float32MultiArray, 'robot/state', 1)
        
        # ROS 2 Subscriber (receiving action from 4090)
        self.sub_action = self.create_subscription(
            Float32MultiArray, 
            'robot/action', 
            self.action_callback, 
            1
        )
        
        # Timer at 30Hz for extracting images
        self.timer = self.create_timer(1.0 / 30.0, self.timer_callback)

    def timer_callback(self):
        try:
            obs = self.robot.get_observation()
            
            # Publish state
            state_msg = Float32MultiArray()
            # obs['observation.state'] is typically a torch Tensor or numpy array
            state_data = obs['observation.state'].cpu().numpy() if hasattr(obs['observation.state'], 'cpu') else obs['observation.state']
            state_msg.data = [float(x) for x in state_data]
            self.pub_state.publish(state_msg)
            
            # Publish cameras (img array is in RGB)
            self.publish_cam(self.pub_cam1, obs['observation.images.camera1'])
            self.publish_cam(self.pub_cam2, obs['observation.images.camera2'])
            self.publish_cam(self.pub_cam3, obs['observation.images.camera3'])
            
        except Exception as e:
            self.get_logger().error(f"Error in observation loop: {e}")

    def publish_cam(self, publisher, img_tensor):
        if img_tensor is None:
            return
        
        if hasattr(img_tensor, 'cpu'):
            img_tensor = img_tensor.cpu().numpy()
        
        # (C, H, W) -> (H, W, C)
        if len(img_tensor.shape) == 3 and img_tensor.shape[0] == 3:
            img_tensor = img_tensor.transpose(1, 2, 0)
        
        # Normalize to uint8 if it's float 0-1
        if img_tensor.dtype in [np.float32, np.float64] and img_tensor.max() <= 1.0:
            img_tensor = (img_tensor * 255.0).astype(np.uint8)

        # Convert RGB to BGR for cv2
        img_bgr = cv2.cvtColor(img_tensor, cv2.COLOR_RGB2BGR)
        ret, buffer = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret:
            msg = CompressedImage()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.format = "jpeg"
            msg.data = buffer.tobytes()
            publisher.publish(msg)

    def action_callback(self, msg):
        try:
            # Reconstruct the dict that lerobot expects
            action_dict = {k: v for k, v in zip(self.action_keys, msg.data)}
            self.robot.send_action(action_dict)
        except Exception as e:
            self.get_logger().error(f"Error executing action: {e}")

    def destroy_node(self):
        self.get_logger().info("Disconnecting robot...")
        if hasattr(self, 'robot') and self.robot:
            self.robot.disconnect()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = LocalArmNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
