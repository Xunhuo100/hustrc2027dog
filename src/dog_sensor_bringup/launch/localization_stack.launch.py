from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("ground_z", default_value="0.0"),
        DeclareLaunchArgument("enable_livox", default_value="false"),
        DeclareLaunchArgument("initial_pose_yaml", default_value=""),
        DeclareLaunchArgument("global_map_path", default_value=""),
        DeclareLaunchArgument("use_prior_map", default_value="false"),
        DeclareLaunchArgument("relocalization_map_dir", default_value=""),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare("dog_sensor_bringup"), "launch", "sensors.launch.py"])),
            launch_arguments={"enable_livox": LaunchConfiguration("enable_livox")}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare("dog_dlio_localization"), "launch", "dog_dlio.launch.py"])),
            launch_arguments={
                "initial_pose_yaml": LaunchConfiguration("initial_pose_yaml"),
                "global_map_path": LaunchConfiguration("global_map_path"),
                "use_prior_map": LaunchConfiguration("use_prior_map"),
                "relocalization_map_dir": LaunchConfiguration("relocalization_map_dir")}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare("dog_perception"), "launch", "perception.launch.py"])),
            launch_arguments={"ground_z": LaunchConfiguration("ground_z")}.items())
    ])
