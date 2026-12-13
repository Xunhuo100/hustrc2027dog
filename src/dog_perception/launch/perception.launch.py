import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    package = get_package_share_directory("dog_perception")
    return LaunchDescription([
        DeclareLaunchArgument("ground_z", default_value="0.0"),
        DeclareLaunchArgument("cloud_topic", default_value="/livox/lidar"),
        Node(package="dog_perception", executable="dog_pointcloud_perception", output="screen",
             parameters=[os.path.join(package, "config", "perception.yaml"),
                         {"cloud_topic": LaunchConfiguration("cloud_topic"),
                          "ground_z": LaunchConfiguration("ground_z")}]),
    ])
