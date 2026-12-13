import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package = get_package_share_directory("dog_sensor_bringup")
    return LaunchDescription([
        DeclareLaunchArgument("enable_livox", default_value="false"),
        Node(package="dog_sensor_bringup", executable="dog_sensor_tf", output="screen",
             parameters=[os.path.join(package, "config", "sensors.yaml")]),
        # Stock msg_MID360_launch.py uses CustomMsg. All consumers here expect PointCloud2.
        Node(package="livox_ros_driver2", executable="livox_ros_driver2_node",
             name="livox_lidar_publisher", output="screen",
             condition=IfCondition(LaunchConfiguration("enable_livox")),
             parameters=[{"xfer_format": 0, "multi_topic": 0, "data_src": 0,
                          "publish_freq": 10.0, "output_data_type": 0,
                          "frame_id": "livox_frame",
                          "user_config_path": PathJoinSubstitution([
                              FindPackageShare("livox_ros_driver2"), "config", "MID360_config.json"])}]),
    ])
