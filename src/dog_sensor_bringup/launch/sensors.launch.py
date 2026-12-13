import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package = get_package_share_directory("dog_sensor_bringup")
    return LaunchDescription([
        DeclareLaunchArgument("enable_livox", default_value="false"),
        Node(package="dog_sensor_bringup", executable="dog_sensor_tf", output="screen",
             parameters=[os.path.join(package, "config", "sensors.yaml")]),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare("livox_ros_driver2"), "launch_ROS2", "msg_MID360_launch.py"])),
            condition=IfCondition(LaunchConfiguration("enable_livox"))),
    ])
