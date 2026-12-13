import time
import math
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
        if self.allow_real_motion or self.resolve_topic_name(self.output_topic) != "/cmd_vel_sim":
            raise RuntimeError("This adapter only supports /cmd_vel_sim")
        self.last_input = -math.inf
        self.create_timer(0.05, self.watchdog)
        self.pub = self.create_publisher(Twist, self.output_topic, 5)
        self.sub = self.create_subscription(Twist, self.input_topic, self.callback, 5)

    def watchdog(self):
        if time.monotonic() - self.last_input > 0.3:
            self.pub.publish(Twist())

    def callback(self, msg):
        out = Twist()
        if all(math.isfinite(v) for v in [msg.linear.x, msg.linear.y, msg.angular.z]):
            self.last_input = time.monotonic()
            scale = self.max_v / max(self.max_v, math.hypot(msg.linear.x, msg.linear.y), 1e-10)
            out.linear.x, out.linear.y = scale * msg.linear.x, scale * msg.linear.y
            out.angular.z = max(-self.max_w, min(self.max_w, msg.angular.z))
        self.pub.publish(out)

def main(args=None):
    rclpy.init(args=args); node = DogTwistAdapter()
    try: rclpy.spin(node)
    finally: node.destroy_node(); rclpy.shutdown()
