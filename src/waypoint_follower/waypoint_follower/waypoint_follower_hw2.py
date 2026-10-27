#!/usr/bin/env python3

import math
import time
import os
import csv

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Imu
from std_msgs.msg import Float32MultiArray

from collections.abc import Callable

from waypoint_follower import kinematics, localization, utils
from waypoint_follower.trajectories_hw2 import TrajectoriesHW2
from waypoint_follower.tag_localization import TagLocalization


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

        self.calib_samples = None # automatic gyro calibration, since value seems to vary
        self.kinematics = kinematics.Kinematics()
        self.pose = localization.Pose()
        self.traj = TrajectoriesHW2(self)

        # Initialize pose from first waypoint.
        node_x, node_y, node_theta = self.waypoints[0]
        self.pose.x = node_x
        self.pose.y = node_y
        self.pose.yaw = node_theta

        # ----------------------------
        # AprilTag world map
        # ----------------------------
        # Format:
        #   tag_id: (x_world, y_world, yaw_world)
        #
        # yaw_world is the orientation of the tag frame in world.
        # self.tag_map = {
        #     0: (0.0, -0.6, 0.0),
        #     1: (1.0, -0.6, 0.0),
        #     2: (1.0,  2.6, math.pi),
        #     3: (0.0,  2.6, math.pi),
        # }

        # based off camera at 0/0
        self.tag_map = {
            0: (1.6,  0.0,  math.pi),
            1: (1.0,  2.6, -0.5 * math.pi),
            2: (-0.6, 2.0,  0.0),
            3: (0.0, -0.5,  0.5 * math.pi),
        }

        self.tag_localizer = TagLocalization(
            node=self,
            tag_map=self.tag_map,
            camera_frame="camera_frame",
            tag_frame_prefix="tag_",
            filter_alpha=0.35,

            # camera in relation to robot center
            camera_x_in_base=0.09,
            camera_y_in_base=0.0,
            camera_yaw_in_base=0.0,
        )

        # If visual pose jumps too much, reject it.
        self.max_visual_position_jump = 0.5
        self.max_visual_yaw_jump = 1.2

        self.last_visual_pose = None
        self.pending_vision = None
        self.tags_seen = 0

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
        self.log_period = 0.5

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

        self.get_logger().info('HW2 waypoint follower started.')
        self.get_logger().info('Subscribing to: imu_data')
        self.get_logger().info('Publishing to: motor_commands')
        self.get_logger().info(f'Logging trajectory to: {self.log_path}')

    def imu_callback(self, msg):
        raw = msg.angular_velocity.z
        if self.calib_samples is not None:
            self.calib_samples.append(raw)
        t = msg.header.stamp.sec + (msg.header.stamp.nanosec * 1e-9)
        return self.pose.imu_update(raw, t)

    def update_visual_localization(self):
        result = self.tag_localizer.estimate_robot_pose()
        if result is None:
            self.tags_seen = 0
            self.log_pose(None)
            return False

        x_vis, y_vis, yaw_vis, tags_used = result
        self.tags_seen = tags_used
        if not self.tag_localizer.fresh:
            return False

        ids = self.tag_localizer.last_ids
        rng = self.tag_localizer.last_range
        pos_jump = math.hypot(x_vis - self.pose.x, y_vis - self.pose.y)
        yaw_jump = abs(utils.wrap_to_pi(yaw_vis - self.pose.yaw))

        # check if robot pose estimate is valid or extreme
        if pos_jump > self.max_visual_position_jump or yaw_jump > self.max_visual_yaw_jump:
            prev = self.pending_vision
            self.pending_vision = (x_vis, y_vis, yaw_vis)

            agrees = (prev is not None
                    and math.hypot(x_vis - prev[0], y_vis - prev[1]) < 0.12
                    and abs(utils.wrap_to_pi(yaw_vis - prev[2])) < 0.15)
            if not agrees:
                self.get_logger().warn(
                    f'Rejecting visual outlier: tags={ids}, rng={rng:.2f}, '
                    f'pos_jump={pos_jump:.2f}, yaw_jump={yaw_jump:.2f}, '
                    f'vis=({x_vis:.2f},{y_vis:.2f},{yaw_vis:.2f}), '
                    f'pose=({self.pose.x:.2f},{self.pose.y:.2f},{self.pose.yaw:.2f})')
                self.log_pose((x_vis, y_vis, yaw_vis, tags_used))
                return False
            self.get_logger().warn('Two consecutive vision fixes agree but differ from pose; trusting vision.')
        self.pending_vision = None

        # is tag close enough to be valid, if so trust it more
        close = rng is not None and rng < 1.5
        self.pose.visual_update(x_vis, 
                                y_vis, 
                                yaw_vis,
                                alpha_pos=0.7 if close else 0.45,
                                alpha_yaw=0.35 if close else 0.20)
        self.last_visual_pose = (x_vis, y_vis, yaw_vis)

        self.log_pose((x_vis, y_vis, yaw_vis, tags_used))
        self.get_logger().info(
            f'VISION ids={ids}, rng={rng:.2f}, vis=({x_vis:.2f}, {y_vis:.2f}, {yaw_vis:.2f}), '
            f'fused=({self.pose.x:.2f}, {self.pose.y:.2f}, {self.pose.yaw:.2f})')
        return True

    def log_pose(self, visual_result):
        now = time.time()
        t = now - self.start_time

        if t - self.last_log_time < self.log_period:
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

    def publish_motor(self, left_cmd, right_cmd):
        left_cmd = utils.clip(
            left_cmd,
            -self.kinematics.motor_cmd_max,
            self.kinematics.motor_cmd_max
        )
        right_cmd = utils.clip(
            right_cmd,
            -self.kinematics.motor_cmd_max,
            self.kinematics.motor_cmd_max
        )

        msg = Float32MultiArray()
        msg.data = [float(left_cmd), float(right_cmd)]
        self.motor_pub.publish(msg)
        return left_cmd, right_cmd

    def stop_robot(self, duration=0.3):
        start = time.time()

        while rclpy.ok() and time.time() - start < duration:
            rclpy.spin_once(self, timeout_sec=0.01)
            # self.update_visual_localization()
            self.publish_motor(0.0, 0.0)
            time.sleep(0.02)

    def wait_for_imu(self):
        self.get_logger().info('Waiting for IMU data...')

        while rclpy.ok() and not self.pose.have_imu:
            rclpy.spin_once(self, timeout_sec=0.05)
            self.publish_motor(0.0, 0.0)
            time.sleep(0.02)

        self.get_logger().info('IMU data received.')

    def calibrate_gyro(self, duration=2.0):
        self.get_logger().info('Calibrating gyro bias, keep the robot still...')
        self.calib_samples = []

        end = time.time() + duration
        while rclpy.ok() and time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            self.publish_motor(0.0, 0.0)
        samples, self.calib_samples = self.calib_samples, None

        if samples:
            self.pose.gyro_bias = sum(samples) / len(samples)
            self.get_logger().info(f'Gyro bias = {self.pose.gyro_bias:.3f} deg/s')
        self.pose.yaw = self.waypoints[0][2]   # drop any drift

    def run_waypoints(self, trajectory: Trajectory | None = None):
        if trajectory is None:
            trajectory = self.traj.drive_to_pose_final_turn

        self.wait_for_imu()
        self.calibrate_gyro()
        self.stop_robot(0.5)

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

        self.stop_robot(1.0)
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

    # try:
    waypoints = read_waypoints_from_file("hw2_waypoints.txt")
    # except Exception:
    #     waypoints = [
    #         (0.0, 0.0, 0.0),
    #         (1.0, 0.0, 0.0),
    #         (1.0, 2.0, math.pi),
    #         (0.0, 0.0, 0.0),
    #     ]

    node = HW2WaypointFollower(waypoints=waypoints)

    try:
        node.run_waypoints(trajectory=node.traj.drive_to_pose_final_turn)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot(0.5)
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()