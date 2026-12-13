import heapq
import math

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node


class DogAStarNavigation(Node):
    """A* plus a bounded proportional tracker.

    The default output is /cmd_vel_navigation. It is never remapped to /cmd_vel
    by this package, which keeps the first integration phase simulation-only.
    """

    def __init__(self):
        super().__init__("dog_astar_navigation")
        self.grid_topic = self.declare_parameter("grid_topic", "/dog/perception/grid_map").value
        self.odom_topic = self.declare_parameter("odom_topic", "/dog/odometry").value
        self.target_x = float(self.declare_parameter("target_x", 1.5).value)
        self.target_y = float(self.declare_parameter("target_y", 0.5).value)
        self.target_yaw = float(self.declare_parameter("target_yaw", 0.0).value)
        self.max_v = float(self.declare_parameter("max_linear_speed", 0.3).value)
        self.max_w = float(self.declare_parameter("max_angular_speed", 0.6).value)
        self.kp_v = float(self.declare_parameter("linear_kp", 0.8).value)
        self.kp_w = float(self.declare_parameter("angular_kp", 1.5).value)
        self.goal_tol = float(self.declare_parameter("goal_tolerance", 0.15).value)
        self.grid = None
        self.pose = None
        self.path_pub = self.create_publisher(Path, "path", 5)
        self.cmd_pub = self.create_publisher(Twist, "cmd_vel_navigation", 5)
        self.create_subscription(OccupancyGrid, self.grid_topic, self.grid_callback, 5)
        self.create_subscription(Odometry, self.odom_topic, self.odom_callback, 5)
        self.create_timer(0.05, self.control)

    def grid_callback(self, msg):
        self.grid = msg

    def odom_callback(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, yaw)

    def control(self):
        stop = Twist()
        if self.grid is None or self.pose is None:
            self.cmd_pub.publish(stop)
            return
        sx, sy, syaw = self.pose
        path = self._astar(sx, sy, self.target_x, self.target_y)
        if not path:
            self.cmd_pub.publish(stop)
            return
        self._publish_path(path)
        wx, wy = path[min(2, len(path) - 1)]
        dx, dy = wx - sx, wy - sy
        dist = math.hypot(dx, dy)
        if math.hypot(self.target_x - sx, self.target_y - sy) <= self.goal_tol:
            err = (self.target_yaw - syaw + math.pi) % (2 * math.pi) - math.pi
            if abs(err) < 0.05:
                self.cmd_pub.publish(stop)
                return
            cmd = Twist()
            cmd.angular.z = max(-self.max_w, min(self.max_w, self.kp_w * err))
            self.cmd_pub.publish(cmd)
            return
        desired = math.atan2(dy, dx)
        heading = (desired - syaw + math.pi) % (2 * math.pi) - math.pi
        cmd = Twist()
        cmd.linear.x = max(0.0, min(self.max_v, self.kp_v * dist)) * max(0.0, math.cos(heading))
        cmd.linear.y = max(-self.max_v, min(self.max_v, self.kp_v * dist * math.sin(heading)))
        cmd.angular.z = max(-self.max_w, min(self.max_w, self.kp_w * heading))
        self.cmd_pub.publish(cmd)

    def _astar(self, sx, sy, gx, gy):
        info = self.grid.info
        def cell(x, y): return (int((x - info.origin.position.x) / info.resolution), int((y - info.origin.position.y) / info.resolution))
        def world(c): return (info.origin.position.x + (c[0] + 0.5) * info.resolution, info.origin.position.y + (c[1] + 0.5) * info.resolution)
        start, goal = cell(sx, sy), cell(gx, gy)
        if not (0 <= start[0] < info.width and 0 <= start[1] < info.height): return []
        if not (0 <= goal[0] < info.width and 0 <= goal[1] < info.height): return []
        def free(c):
            if not (0 <= c[0] < info.width and 0 <= c[1] < info.height):
                return False
            value = self.grid.data[c[1] * info.width + c[0]]
            return 0 <= value < 50
        if not free(goal): return []
        queue, came, cost = [(0, start)], {}, {start: 0}
        while queue:
            _, cur = heapq.heappop(queue)
            if cur == goal:
                out = []
                while cur in came: out.append(world(cur)); cur = came[cur]
                out.append(world(start)); return list(reversed(out))
            for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                nxt = (cur[0] + dx, cur[1] + dy)
                if not free(nxt): continue
                new_cost = cost[cur] + (1.4142 if dx and dy else 1.0)
                if new_cost < cost.get(nxt, float("inf")):
                    cost[nxt] = new_cost; came[nxt] = cur
                    h = math.hypot(goal[0] - nxt[0], goal[1] - nxt[1])
                    heapq.heappush(queue, (new_cost + h, nxt))
        return []

    def _publish_path(self, points):
        msg = Path(); msg.header.frame_id = self.grid.header.frame_id; msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in points:
            pose = PoseStamped(); pose.header = msg.header; pose.pose.position.x, pose.pose.position.y = x, y; pose.pose.orientation.w = 1.0; msg.poses.append(pose)
        self.path_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args); node = DogAStarNavigation()
    try: rclpy.spin(node)
    finally: node.destroy_node(); rclpy.shutdown()
