import math
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Header
from rclpy.duration import Duration
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
import tf2_ros
from visualization_msgs.msg import Marker, MarkerArray


class DogPointcloudPerception(Node):
    """A deterministic, parameter-only 2-D obstacle pipeline.

    The node intentionally publishes only perception products. It never publishes
    velocity commands and therefore cannot take control of the robot.
    """

    def __init__(self):
        super().__init__("dog_pointcloud_perception")
        self.cloud_topic = self.declare_parameter("cloud_topic", "/livox/lidar").value
        self.frame_id = self.declare_parameter("output_frame", "base").value
        self.resolution = float(self.declare_parameter("grid_resolution", 0.05).value)
        self.x_min = float(self.declare_parameter("x_min", -5.0).value)
        self.x_max = float(self.declare_parameter("x_max", 5.0).value)
        self.y_min = float(self.declare_parameter("y_min", -5.0).value)
        self.y_max = float(self.declare_parameter("y_max", 5.0).value)
        self.z_min = float(self.declare_parameter("z_min", 0.08).value)
        self.z_max = float(self.declare_parameter("z_max", 1.8).value)
        self.voxel = float(self.declare_parameter("voxel_size", 0.08).value)
        self.ground_z = float(self.declare_parameter("ground_z", 0.0).value)
        self.ground_band = float(self.declare_parameter("ground_band", 0.06).value)
        self.cluster_radius = float(self.declare_parameter("cluster_radius", 0.25).value)
        self.min_cluster_size = int(self.declare_parameter("min_cluster_size", 5).value)
        self.max_cluster_size = int(self.declare_parameter("max_cluster_size", 2000).value)
        self.inflate_radius = float(self.declare_parameter("inflate_radius", 0.20).value)
        self.publish_debug = bool(self.declare_parameter("publish_debug_cloud", True).value)
        self.width = max(1, int(math.ceil((self.x_max - self.x_min) / self.resolution)))
        self.height = max(1, int(math.ceil((self.y_max - self.y_min) / self.resolution)))
        self.cloud_pub = self.create_publisher(PointCloud2, "/dog/perception/filtered_cloud", 5)
        self.ground_pub = self.create_publisher(PointCloud2, "/dog/perception/ground_cloud", 5)
        self.grid_pub = self.create_publisher(OccupancyGrid, "/dog/perception/grid_map", 5)
        self.marker_pub = self.create_publisher(MarkerArray, "/dog/perception/obstacle_markers", 5)
        self.sub = self.create_subscription(PointCloud2, self.cloud_topic, self.callback, qos_profile_sensor_data)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.warned_tf = False
        self.get_logger().info(f"Perception listening to {self.cloud_topic}, output frame {self.frame_id}")

    def callback(self, msg):
        if not msg.width or not msg.height or not {"x", "y", "z"}.issubset(f.name for f in msg.fields):
            return
        raw = point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
        if isinstance(raw, np.ndarray) and raw.dtype.names:
            points = np.column_stack([raw[k] for k in ("x", "y", "z")]).astype(np.float32)
        else:
            points = np.asarray(list(raw), dtype=np.float32)
        if points.size == 0:
            return
        points = points.reshape((-1, 3))
        points = points[np.isfinite(points).all(axis=1)]
        if not points.size or not msg.header.frame_id:
            return
        source_frame = msg.header.frame_id
        if source_frame != self.frame_id:
            try:
                transform = self.tf_buffer.lookup_transform(
                    self.frame_id, source_frame, rclpy.time.Time.from_msg(msg.header.stamp),
                    timeout=Duration(seconds=0.05))
                points = self._transform(points, transform.transform)
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
                if not self.warned_tf:
                    self.get_logger().warning(f"Waiting for TF {self.frame_id} <- {source_frame}")
                    self.warned_tf = True
                return
        points = points[(points[:, 0] >= self.x_min) & (points[:, 0] < self.x_max) &
                        (points[:, 1] >= self.y_min) & (points[:, 1] < self.y_max)]
        height = points[:, 2] - self.ground_z
        ground = points[np.abs(height) <= self.ground_band]
        obstacles = points[(height >= self.z_min) & (height <= self.z_max)]
        if self.voxel > 0 and len(obstacles):
            keys = np.floor(obstacles / self.voxel).astype(np.int32)
            _, unique = np.unique(keys, axis=0, return_index=True)
            obstacles = obstacles[np.sort(unique)]
        clusters = self._clusters(obstacles)
        grid = self._grid(clusters)
        grid.header.stamp = msg.header.stamp
        self.grid_pub.publish(grid)
        self.marker_pub.publish(self._markers(clusters, msg.header.stamp))
        header = Header(stamp=msg.header.stamp, frame_id=self.frame_id)
        if self.publish_debug:
            self.cloud_pub.publish(self._cloud(obstacles, header))
            self.ground_pub.publish(self._cloud(ground, header))

    def _clusters(self, points):
        if len(points) == 0:
            return []
        xy = points[:, :2]
        cell = max(self.cluster_radius, 1e-3)
        bins = {}
        for i, p in enumerate(xy):
            bins.setdefault((int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell))), []).append(i)
        unseen = set(range(len(points)))
        result = []
        while unseen:
            seed = unseen.pop()
            queue = deque([seed])
            group = [seed]
            while queue:
                idx = queue.popleft()
                p = xy[idx]
                bx, by = int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for cand in bins.get((bx + dx, by + dy), []):
                            if cand in unseen and np.linalg.norm(xy[cand] - p) <= self.cluster_radius:
                                unseen.remove(cand)
                                queue.append(cand)
                                group.append(cand)
            if self.min_cluster_size <= len(group) <= self.max_cluster_size:
                result.append(points[group])
        return result

    def _grid(self, clusters):
        data = np.zeros(self.width * self.height, dtype=np.int8)
        for cluster in clusters:
            center = cluster[:, :2].mean(axis=0)
            radius = max(self.inflate_radius, float(np.max(np.linalg.norm(cluster[:, :2] - center, axis=1))))
            ix0 = max(0, int((center[0] - radius - self.x_min) / self.resolution))
            ix1 = min(self.width - 1, int((center[0] + radius - self.x_min) / self.resolution))
            iy0 = max(0, int((center[1] - radius - self.y_min) / self.resolution))
            iy1 = min(self.height - 1, int((center[1] + radius - self.y_min) / self.resolution))
            for iy in range(iy0, iy1 + 1):
                for ix in range(ix0, ix1 + 1):
                    x = self.x_min + (ix + 0.5) * self.resolution
                    y = self.y_min + (iy + 0.5) * self.resolution
                    if (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius ** 2:
                        data[iy * self.width + ix] = 100
        msg = OccupancyGrid()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = self.resolution
        msg.info.width, msg.info.height = self.width, self.height
        msg.info.origin.position.x, msg.info.origin.position.y = self.x_min, self.y_min
        msg.info.origin.orientation.w = 1.0
        msg.data = data.tolist()
        return msg

    def _markers(self, clusters, stamp):
        out = MarkerArray()
        out.markers.append(Marker(action=Marker.DELETEALL))
        for i, cluster in enumerate(clusters):
            lo, hi = cluster[:, :3].min(axis=0), cluster[:, :3].max(axis=0)
            marker = Marker()
            marker.header.frame_id, marker.header.stamp = self.frame_id, stamp
            marker.ns, marker.id, marker.type = "dog_obstacles", i, Marker.CUBE
            marker.action = Marker.ADD
            marker.pose.position.x = float((lo[0] + hi[0]) / 2)
            marker.pose.position.y = float((lo[1] + hi[1]) / 2)
            marker.pose.position.z = float((lo[2] + hi[2]) / 2)
            marker.pose.orientation.w = 1.0
            marker.scale.x = float(max(0.05, hi[0] - lo[0] + 2 * self.inflate_radius))
            marker.scale.y = float(max(0.05, hi[1] - lo[1] + 2 * self.inflate_radius))
            marker.scale.z = float(max(0.05, hi[2] - lo[2]))
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1.0, 0.2, 0.1, 0.65
            out.markers.append(marker)
        return out

    @staticmethod
    def _transform(points, transform):
        qx, qy, qz, qw = transform.rotation.x, transform.rotation.y, transform.rotation.z, transform.rotation.w
        matrix = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]], dtype=np.float32)
        translation = np.array([transform.translation.x, transform.translation.y, transform.translation.z], dtype=np.float32)
        return points @ matrix.T + translation

    @staticmethod
    def _cloud(points, header):
        fields = [PointField(name=n, offset=i * 4, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate(("x", "y", "z"))]
        return point_cloud2.create_cloud(header, fields, points.tolist())


def main(args=None):
    rclpy.init(args=args)
    node = DogPointcloudPerception()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
