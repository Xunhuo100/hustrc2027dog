import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    package = get_package_share_directory("dog_relocalization")
    return LaunchDescription([
        DeclareLaunchArgument("pointcloud_topic", default_value="/livox/lidar"),
        DeclareLaunchArgument("map_dir", default_value=""),
        Node(package="dog_relocalization", executable="relocalization_server_node", output="screen",
             parameters=[os.path.join(package, "config", "relocalization.yaml"), {
                 "pointcloud_topic": LaunchConfiguration("pointcloud_topic"),
                 "relocalization/map_dir": LaunchConfiguration("map_dir")
             }])
    ])
