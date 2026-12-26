import sys
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from stable_baselines3 import PPO
from burger_env import make_obs, MAX_V, MAX_W

class Navigator(Node):
    def __init__(self, forward, left):
        super().__init__("ppo_navigator")
        self.model = PPO.load("ppo_burger", device="cpu")
        self.offset = np.array([forward, left])   # goal relative to start pose
        self.goal = self.pos = self.scan = None
        self.yaw, self.last_turn, self.done = 0.0, 0.0, False
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_timer(0.2, self.control)      # 5 Hz, same as training

    def on_scan(self, msg):
        self.scan = np.array(msg.ranges)

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.pos = np.array([p.x, p.y])
        self.yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
        if self.goal is None:
            c, s = np.cos(self.yaw), np.sin(self.yaw)
            self.goal = self.pos + np.array([[c, -s], [s, c]]) @ self.offset

    def control(self):
        if self.done or self.scan is None or self.goal is None:
            return
        distance = np.linalg.norm(self.goal - self.pos)
        if distance < 0.2:
            self.pub.publish(Twist())
            self.done = True
            self.get_logger().info("Goal reached!")
            return

        obs = make_obs(self.scan, self.pos, self.yaw, self.goal, self.last_turn)
        action, _ = self.model.predict(obs, deterministic=True)
        self.last_turn = float(action[1])

        cmd = Twist()
        cmd.linear.x = (float(action[0]) + 1) / 2 * MAX_V
        cmd.angular.z = self.last_turn * MAX_W

        front = np.concatenate([self.scan[:30], self.scan[-30:]])
        front = front[np.isfinite(front) & (front > 0)]
        if front.size and front.min() < 0.18:     # safety shield
            cmd.linear.x = 0.0

        self.pub.publish(cmd)
        self.get_logger().info(f"distance to goal: {distance:.2f}", throttle_duration_sec=1.0)

def main():
    forward = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
    left = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Navigator(forward, left)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.pub.publish(Twist())   # stop the robot
    node.destroy_node()
    rclpy.shutdown()

main()