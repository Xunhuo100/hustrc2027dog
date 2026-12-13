from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node


class DogTwistAdapter(Node):
    """Copies simulation navigation commands and keeps real output disabled."""
    def __init__(self):
        super().__init__("dog_twist_adapter")
        self.input_topic = self.declare_parameter("input_topic", "/cmd_vel_navigation").value
        self.output_topic = self.declare_parameter("output_topic", "/cmd_vel_sim").value
        self.allow_real_motion = bool(self.declare_parameter("allow_real_motion", False).value)
        self.max_v = float(self.declare_parameter("max_linear_speed", 0.3).value)
        self.max_w = float(self.declare_parameter("max_angular_speed", 0.6).value)
        self.pub = self.create_publisher(Twist, self.output_topic, 5)
        self.sub = self.create_subscription(Twist, self.input_topic, self.callback, 5)
        if self.allow_real_motion:
            self.get_logger().fatal("allow_real_motion is true. This node is not permitted for real control in phase one.")

    def callback(self, msg):
        if self.allow_real_motion:
            return
        out = Twist(); out.linear.x = max(-self.max_v, min(self.max_v, msg.linear.x)); out.linear.y = max(-self.max_v, min(self.max_v, msg.linear.y)); out.angular.z = max(-self.max_w, min(self.max_w, msg.angular.z)); self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args); node = DogTwistAdapter()
    try: rclpy.spin(node)
    finally: node.destroy_node(); rclpy.shutdown()
