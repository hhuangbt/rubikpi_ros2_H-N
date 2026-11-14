#!/usr/bin/env python3

import math
import time

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Imu
from std_msgs.msg import Float32MultiArray

import os
from collections.abc import Callable

from waypoint_follower.estimation import localization
from waypoint_follower.core import kinematics, utils
from hw1.trajectories import Trajectories

Trajectory = Callable[[float, float, float], None]

WAYPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'waypoints')

class IMUWaypointFollower(Node):
    def __init__(self, waypoints: list[tuple[float, float, float]] | None=None):
        super().__init__('imu_waypoint_follower')

        # ----------------------------
        # Waypoints: x, y, theta
        # theta is relative to the robot's initial heading.
        # Unit: meters and radians.
        # ----------------------------
        if waypoints is None:
            self.waypoints = [
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (1.0, 1.0, 1.57),
                (2.0, 1.0, 0.0),
                (2.0, 2.0, -1.57),
                (1.0, 1.0, -0.78),
                (0.0, 0.0, 0.0),
            ]
        else:
            self.waypoints = waypoints
        
        self.kinematics = kinematics.Kinematics()
        self.pose = localization.Pose()
        self.traj = Trajectories(self)

        # set dead reckoning to frame from first waypoint
        node_x, node_y, _ = self.waypoints[0]
        self.pose.x, self.pose.y = node_x, node_y

        # ----------------------------
        # ROS interfaces
        # ----------------------------
        self.imu_sub = self.create_subscription(
            Imu,
            'imu_data',
            self.imu_callback,
            10
        )

        self.motor_pub = self.create_publisher(
            Float32MultiArray,
            'motor_commands',
            10
        )

        self.get_logger().info('IMU waypoint follower started.')
        self.get_logger().info('Subscribing to: imu_data')
        self.get_logger().info('Publishing to: motor_commands')
        self.get_logger().info(
            f'left_scale={self.kinematics.left_forward_scale}, '
            f'right_scale={self.kinematics.right_forward_scale}, '
            f'base_forward_cmd={self.kinematics.base_forward_cmd} '
            f'Slip factor: {self.kinematics.tw_multiplier:.2f} '
            f'(effective width {self.kinematics.effective_width:.3f} m)'
        )

    def imu_callback(self, msg):
        # raw = yaw_from_quaternion(msg.orientation)
        # use raw gyro since appears to be more accurate
        raw = msg.angular_velocity.z # in deg/s so no yaw_from_quaternion
        t = msg.header.stamp.sec + (msg.header.stamp.nanosec * 1e-9)

        return self.pose.imu_update(raw, t)


    def publish_motor(self, left_cmd, right_cmd):
        left_cmd = utils.clip(left_cmd, -self.kinematics.motor_cmd_max, self.kinematics.motor_cmd_max)
        right_cmd = utils.clip(right_cmd, -self.kinematics.motor_cmd_max, self.kinematics.motor_cmd_max)

        msg = Float32MultiArray()
        msg.data = [float(left_cmd), float(right_cmd)]
        self.motor_pub.publish(msg)
        return left_cmd, right_cmd

    def stop_robot(self, duration=0.3):
        start = time.time()

        while rclpy.ok() and time.time() - start < duration:
            rclpy.spin_once(self, timeout_sec=0.01)
            self.publish_motor(0.0, 0.0)
            time.sleep(0.02)

    def wait_for_imu(self):
        self.get_logger().info('Waiting for IMU data...')

        while rclpy.ok() and not self.pose.have_imu:
            rclpy.spin_once(self, timeout_sec=0.05)
            self.publish_motor(0.0, 0.0)
            time.sleep(0.02)

        self.get_logger().info('IMU data received.')


    def run_waypoints(self, trajectory: Trajectory | None = None, pause: bool=True):
        if trajectory is None:
            trajectory = self.traj.turn_straight_final_turn
        self.wait_for_imu()
        self.stop_robot(0.5)

        self.get_logger().info('Starting waypoint traversal.')

        # Start at waypoint 0, move toward waypoint 1, then waypoint 2, etc.
        for i in range(1, len(self.waypoints)):
            x0, y0, theta0 = self.waypoints[i - 1]
            x1, y1, theta1 = self.waypoints[i]

            dx = x1 - x0
            dy = y1 - y0

            # hypot = sqrt(dx**2 + dy**2)
            segment_distance = math.hypot(dx, dy)
            segment_heading = math.atan2(dy, dx)

            self.get_logger().info(
                f'========== Segment {i} =========='
            )
            self.get_logger().info(
                f'From WP {i - 1}: '
                f'({x0:.2f}, {y0:.2f}, {theta0:.2f}) '
                f'to WP {i}: '
                f'({x1:.2f}, {y1:.2f}, {theta1:.2f})'
            )
            self.get_logger().info(
                f'Segment distance={segment_distance:.3f} m, '
                f'segment heading={segment_heading:.3f} rad, '
                f'final heading={theta1:.3f} rad'
            )

            trajectory(x1, y1, theta1)

        self.stop_robot(1.0)
        self.get_logger().info('All waypoints completed.')


def read_waypoints_from_file(file_name: str="waypoints.txt"):
    path = file_name if os.path.isabs(file_name) else os.path.join(WAYPOINT_DIR, file_name)
    waypoints = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            x, y, theta = (float(v) for v in line.split(','))
            waypoints.append((x, y, theta))
        return waypoints
    return None

def main(args=None):
    rclpy.init(args=args)

    # node = IMUWaypointFollower(waypoints=read_waypoints_from_file("turn_test.txt"))
    node = IMUWaypointFollower(waypoints=read_waypoints_from_file("hw2_waypoints.txt"))

    try:
        node.run_waypoints(trajectory=node.traj.turn_straight_final_turn)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot(0.5)
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()