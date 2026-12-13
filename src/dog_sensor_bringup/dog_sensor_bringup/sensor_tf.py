import rclpy
from rclpy.node import Node
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
from geometry_msgs.msg import TransformStamped


class DogSensorTF(Node):
    def __init__(self):
        super().__init__("dog_sensor_tf")
        self.base_frame = self.declare_parameter("base_frame", "base").value
        self.lidar_frame = self.declare_parameter("lidar_frame", "livox_frame").value
        self.imu_frame = self.declare_parameter("imu_frame", "imu").value
        self.lidar_t = self.declare_parameter("lidar_translation", [0.0, 0.0, 0.0]).value
        self.lidar_r = self.declare_parameter("lidar_rpy", [0.0, 0.0, 0.0]).value
        self.imu_t = self.declare_parameter("imu_translation", [0.0, 0.0, 0.0]).value
        self.imu_r = self.declare_parameter("imu_rpy", [0.0, 0.0, 0.0]).value
        self.broadcaster = StaticTransformBroadcaster(self)
        self.publish()

    @staticmethod
    def quaternion(roll, pitch, yaw):
        import math
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)

    def publish(self):
        transforms = []
        for child, t, r in ((self.lidar_frame, self.lidar_t, self.lidar_r), (self.imu_frame, self.imu_t, self.imu_r)):
            msg = TransformStamped(); msg.header.stamp = self.get_clock().now().to_msg(); msg.header.frame_id = self.base_frame; msg.child_frame_id = child
            msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = [float(v) for v in t]
            msg.transform.rotation.x, msg.transform.rotation.y, msg.transform.rotation.z, msg.transform.rotation.w = self.quaternion(*[float(v) for v in r])
            transforms.append(msg)
        self.broadcaster.sendTransform(transforms)


def main(args=None):
    rclpy.init(args=args); node = DogSensorTF(); rclpy.spin(node); node.destroy_node(); rclpy.shutdown()
