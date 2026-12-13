import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    package = get_package_share_directory("dog_navigation")
    config = os.path.join(package, "config", "navigation.yaml")
    return LaunchDescription([
        Node(package="dog_navigation", executable="dog_astar_navigation", output="screen",
             parameters=[config]),
        Node(package="dog_navigation", executable="dog_twist_adapter", output="screen",
             parameters=[config]),
    ])
