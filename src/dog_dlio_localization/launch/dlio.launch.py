from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import UnlessCondition
import math
import yaml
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
        DeclareLaunchArgument("initial_pose_yaml", default_value=""),
        OpaqueFunction(function=start_odom, args=[dlio, params]),
        Node(package="dog_dlio_localization", executable="dlio_map_node", output="both",
             condition=UnlessCondition(LaunchConfiguration("use_prior_map")),
             parameters=[dlio, params, {
                 "map/global_map_path": LaunchConfiguration("global_map_path"),
                 "use_prior_map": LaunchConfiguration("use_prior_map"),
                 "relocalization/map_dir": LaunchConfiguration("relocalization_map_dir")
             }], remappings=[("keyframes", "/dog/keyframe_cloud")]),
    ])

def start_odom(context, dlio, params):
    initial = {}
    path = LaunchConfiguration("initial_pose_yaml").perform(context)
    if path:
        with open(path, encoding="utf-8") as stream:
            values = yaml.safe_load(stream)["dlio_odom_node"]["ros__parameters"]["initial_pose"]
        initial = {"initial_pose." + key: float(values[key])
                   for key in ("x", "y", "z", "roll", "pitch", "yaw")}
        if not all(math.isfinite(v) for v in initial.values()):
            raise ValueError("Nonfinite initial pose")
    return [Node(package="dog_dlio_localization", executable="dlio_odom_node", output="both",
             parameters=[dlio, params, initial, {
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
                 ("deskewed", "/dog/deskewed")])]
