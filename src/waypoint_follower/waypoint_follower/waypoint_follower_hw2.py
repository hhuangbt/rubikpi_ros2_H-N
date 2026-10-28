#!/usr/bin/env python3

import math
import time
import os
import csv

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Imu

from collections.abc import Callable

from waypoint_follower.core import config as cfg, kinematics, utils
from waypoint_follower.estimation import localization
from waypoint_follower.control.drive import Drive
from waypoint_follower.control.trajectories_hw2 import TrajectoriesHW2
from waypoint_follower.estimation.tag_localization import TagLocalization


Trajectory = Callable[[float, float, float], None]

WAYPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'waypoints')

class HW2WaypointFollower(Node):
    def __init__(self, waypoints: list[tuple[float, float, float]] | None = None):
        super().__init__('hw2_waypoint_follower')

        if waypoints is None:
            self.waypoints = [
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (1.0, 2.0, math.pi),
                (0.0, 0.0, 0.0),
            ]
        else:
            self.waypoints = waypoints

        self.kinematics = kinematics.Kinematics()
        self.drive = Drive(self, self.kinematics)
        self.pose = localization.Pose()
        self.traj = TrajectoriesHW2(self)

        # Initialize pose from first waypoint.
        node_x, node_y, node_theta = self.waypoints[0]
        self.pose.x = node_x
        self.pose.y = node_y
        self.pose.yaw = node_theta

        self.tag_localizer = TagLocalization(node=self)

        # ----------------------------
        # Logging for report
        # ----------------------------
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.log_path = os.path.join(os.getcwd(), f"hw2_trajectory_{stamp}.csv")
        # self.log_file = open(self.log_path, "w", newline="")
        # self.csv_writer = csv.writer(self.log_file)
        # self.csv_writer.writerow([
        #     "time",
        #     "x",
        #     "y",
        #     "yaw",
        #     "x_vis",
        #     "y_vis",
        #     "yaw_vis",
        #     "tags_used",
        #     "target_x",
        #     "target_y",
        #     "target_yaw",
        # ])
        self.start_time = time.time()
        self.current_target = (0.0, 0.0, 0.0)
        self.last_log_time = 0.0

        # ----------------------------
        # ROS interfaces
        # ----------------------------
        self.imu_sub = self.create_subscription(
            Imu,
            'imu_data',
            self.imu_callback,
            10
        )

        self.get_logger().info('HW2 waypoint follower started.')
        self.get_logger().info('Subscribing to: imu_data')
        self.get_logger().info('Publishing to: motor_commands')
        self.get_logger().info(f'Logging trajectory to: {self.log_path}')

    def imu_callback(self, msg):
        raw = msg.angular_velocity.z
        t = msg.header.stamp.sec + (msg.header.stamp.nanosec * 1e-9)
        return self.pose.imu_update(raw, t)

    @property
    def tags_seen(self):
        # 1 if the last tag lookup produced a usable pose, else 0 (read by the controllers' logs).
        return 0 if self.pose.last_vis is None else 1

    def log_pose(self, visual_result):
        now = time.time()
        t = now - self.start_time

        if t - self.last_log_time < cfg.LOG_PERIOD:
            return

        self.last_log_time = t

        if visual_result is None:
            x_vis = ""
            y_vis = ""
            yaw_vis = ""
            tags_used = 0
        else:
            x_vis, y_vis, yaw_vis, tags_used = visual_result

        tx, ty, tyaw = self.current_target

        # self.csv_writer.writerow([
        #     f"{t:.3f}",
        #     f"{self.pose.x:.4f}",
        #     f"{self.pose.y:.4f}",
        #     f"{self.pose.yaw:.4f}",
        #     x_vis if x_vis == "" else f"{x_vis:.4f}",
        #     y_vis if y_vis == "" else f"{y_vis:.4f}",
        #     yaw_vis if yaw_vis == "" else f"{yaw_vis:.4f}",
        #     tags_used,
        #     f"{tx:.4f}",
        #     f"{ty:.4f}",
        #     f"{tyaw:.4f}",
        # ])
        # self.log_file.flush()

    def wait_for_imu(self):
        self.get_logger().info('Waiting for IMU data...')

        while rclpy.ok() and not self.pose.have_imu:
            rclpy.spin_once(self, timeout_sec=0.05)
            self.drive.publish_motor(0.0, 0.0)
            time.sleep(0.02)

        self.get_logger().info('IMU data received.')

    def calibrate_gyro(self, duration=cfg.GYRO_CAL_SECONDS):
        self.get_logger().info('Calibrating gyro bias, keep the robot still...')
        self.pose.start_calibration()

        end = time.time() + duration
        while rclpy.ok() and time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            self.drive.publish_motor(0.0, 0.0)

        # also resets yaw to the start heading to drop any drift
        bias = self.pose.finish_calibration(self.waypoints[0][2])
        if bias is not None:
            self.get_logger().info(f'Gyro bias = {bias:.3f} deg/s')

    def run_waypoints(self, trajectory: Trajectory | None = None):
        if trajectory is None:
            trajectory = self.traj.drive_to_pose_final_turn

        self.wait_for_imu()
        self.calibrate_gyro()
        self.drive.stop_robot(0.5)

        self.get_logger().info('Starting HW2 waypoint traversal.')

        for i in range(1, len(self.waypoints)):
            x0, y0, theta0 = self.waypoints[i - 1]
            x1, y1, theta1 = self.waypoints[i]

            self.current_target = (x1, y1, theta1)

            dx = x1 - x0
            dy = y1 - y0
            segment_distance = math.hypot(dx, dy)
            segment_heading = math.atan2(dy, dx)

            self.get_logger().info(f'========== Segment {i} ==========')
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

            # Record waypoint error after stopping.
            trans_err = math.hypot(self.pose.x - x1, self.pose.y - y1)
            rot_err = abs(utils.wrap_to_pi(self.pose.yaw - theta1))
            self.get_logger().info(
                f'WAYPOINT {i} ERROR: '
                f'translation={trans_err:.3f} m, '
                f'rotation={rot_err:.3f} rad'
            )

        self.drive.stop_robot(1.0)
        self.get_logger().info('All HW2 waypoints completed.')

    def destroy_node(self):
        # try:
            # self.log_file.close()
        # except Exception:
        #     pass
        super().destroy_node()


def read_waypoints_from_file(file_name: str = "hw2_waypoints.txt"):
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


def main(args=None):
    rclpy.init(args=args)

    waypoints = read_waypoints_from_file("hw2_waypoints.txt")

    node = HW2WaypointFollower(waypoints=waypoints)

    try:
        node.run_waypoints(trajectory=node.traj.drive_to_pose_final_turn)
    except KeyboardInterrupt:
        pass
    finally:
        node.drive.stop_robot(0.5)
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()