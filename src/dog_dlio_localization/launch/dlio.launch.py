from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package = FindPackageShare("dog_dlio_localization")
    params = PathJoinSubstitution([package, "cfg", "params.yaml"])
    dlio = PathJoinSubstitution([package, "cfg", "dlio.yaml"])
    return LaunchDescription([
        DeclareLaunchArgument("pointcloud_topic", default_value="/livox/lidar"),
        DeclareLaunchArgument("imu_topic", default_value="/livox/imu"),
        DeclareLaunchArgument("global_map_path", default_value=""),
        DeclareLaunchArgument("use_prior_map", default_value="false"),
        DeclareLaunchArgument("relocalization_map_dir", default_value=""),
        DeclareLaunchArgument("rviz", default_value="false"),
        Node(package="dog_dlio_localization", executable="dlio_odom_node", output="both",
             parameters=[dlio, params, {
                 "map/global_map_path": LaunchConfiguration("global_map_path"),
                 "use_prior_map": LaunchConfiguration("use_prior_map"),
                 "relocalization/map_dir": LaunchConfiguration("relocalization_map_dir")
             }], remappings=[
                 ("pointcloud", LaunchConfiguration("pointcloud_topic")),
                 ("imu", LaunchConfiguration("imu_topic")),
                 ("odom", "/dog/odometry"),
                 ("pose", "/dog/pose"),
                 ("path", "/dog/path"),
                 ("kf_pose", "/dog/keyframes"),
                 ("kf_cloud", "/dog/keyframe_cloud"),
                 ("deskewed", "/dog/deskewed")]),
        Node(package="dog_dlio_localization", executable="dlio_map_node", output="both",
             parameters=[dlio, params, {
                 "map/global_map_path": LaunchConfiguration("global_map_path"),
                 "use_prior_map": LaunchConfiguration("use_prior_map"),
                 "relocalization/map_dir": LaunchConfiguration("relocalization_map_dir")
             }], remappings=[("keyframes", "/dog/keyframe_cloud")]),
    ])
