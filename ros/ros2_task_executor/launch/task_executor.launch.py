"""Launch the ROS 2 Task Executor node.

用法：
    ros2 launch ros2_task_executor task_executor.launch.py
    ros2 launch ros2_task_executor task_executor.launch.py config:=/abs/path/config.yaml
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_config = os.path.join(
        get_package_share_directory("ros2_task_executor"), "config", "config.yaml"
    )
    config_arg = DeclareLaunchArgument(
        "config", default_value=default_config, description="主設定 config.yaml 路徑"
    )

    node = Node(
        package="ros2_task_executor",
        executable="executor_node",
        name="task_executor",
        output="screen",
        arguments=["--config", LaunchConfiguration("config")],
        # GTX 1650 4GB：建議啟用 expandable_segments 緩解碎片（§8.2）
        additional_env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )

    return LaunchDescription([config_arg, node])
