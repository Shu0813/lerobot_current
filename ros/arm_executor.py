import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class ArmExecutor(Node):
    def __init__(self):
        super().__init__('arm_executor')
        # 訂閱與 4090 相同的 Topic
        self.subscription = self.create_subscription(
            String,
            'arm_commands',
            self.listener_callback,
            10)
        self.get_logger().info('--- SO101 執行端已上線，等待 4090 指令 ---')

    def listener_callback(self, msg):
        command = msg.data
        self.get_logger().info(f'收到4090指令: "{command}"')
        
        # 這裡未來整合你的 LeRobot / ACT 推論代碼
        if command == "pick_flathead":
            self.execute_action("一字螺絲起子")
        elif command == "pick_phillips":
            self.execute_action("十字螺絲起子")
        else:
            self.get_logger().warn(f"未知指令: {command}")

    def execute_action(self, tool_name):
        print(f"[執行中] 啟動 SO101：夾取 {tool_name}")
        # 這裡放置觸發手臂動作的 function

def main(args=None):
    rclpy.init(args=args)
    node = ArmExecutor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()