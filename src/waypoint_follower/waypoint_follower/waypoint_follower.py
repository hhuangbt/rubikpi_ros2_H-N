#!/usr/bin/env python3

import math
import time
import os
import csv
import json

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Imu

from collections.abc import Callable

from waypoint_follower.core import config as cfg, kinematics, utils, world_map as wm
from waypoint_follower.estimation import localization
from waypoint_follower.control.drive import Drive
# from waypoint_follower.control.trajectories import TrajectoriesHW2
from waypoint_follower.control.trajectories import TrajectoriesHW3, TrajectoriesHW2
from waypoint_follower.estimation.tag_localization import TagLocalization

from waypoint_follower.path_planning.representation import make_representation
from waypoint_follower.path_planning.search import Search, make_search
from waypoint_follower.path_planning.arena_filling import make_filler

Trajectory = Callable[[float, float, float], None]

# WAYPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'waypoints')



#Maybe we should change the name here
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

        self.kinematics = kinematics.make_kinematics()
        self.drive = Drive(self, self.kinematics)
        self.pose = localization.Pose()
        # self.traj = TrajectoriesHW2(self)
        self.traj = TrajectoriesHW3(self)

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
        self.log_file = open(self.log_path, "w", newline="")
        self.csv_writer = csv.writer(self.log_file)
        self.csv_writer.writerow([
            "time",
            "x",
            "y",
            "yaw",
            "target_x",
            "target_y",
            "target_yaw",
        ])
        self.start_time = time.time()
        self.current_target = (0.0, 0.0, 0.0)
        self.last_log_time = 0.0

        # # landmark map snapshots (one row per tag per snapshot), for the SLAM report
        # self.map_path = os.path.join(os.getcwd(), f"hw3_landmarks_{stamp}.csv")
        # self.map_file = open(self.map_path, "w", newline="")
        # self.map_writer = csv.writer(self.map_file)
        # self.map_writer.writerow(["time", "lap", "tag_id", "x", "y", "var_x", "cov_xy", "var_y"])
        # self.lap = 0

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
        # self.get_logger().info(f'Logging landmark map to: {self.map_path}')

    def imu_callback(self, msg):
        raw = msg.angular_velocity.z
        t = msg.header.stamp.sec + (msg.header.stamp.nanosec * 1e-9)
        return self.pose.imu_update(raw, t)

    def log_pose(self):
        now = time.time()
        t = now - self.start_time

        if t - self.last_log_time < cfg.LOG_PERIOD:
            return

        self.last_log_time = t

        tx, ty, tyaw = self.current_target

        self.csv_writer.writerow([
            f"{t:.3f}",
            f"{self.pose.x:.4f}",
            f"{self.pose.y:.4f}",
            f"{self.pose.yaw:.4f}",
            f"{tx:.4f}",
            f"{ty:.4f}",
            f"{tyaw:.4f}",
        ])
        self.log_file.flush()

    # def log_landmarks(self):
        # """Write the current landmark map (position + 2x2 covariance per tag), tagged with the lap."""
        # landmarks = self.pose.estimator.landmark_map()
        # if not landmarks:
            # return

        # t = time.time() - self.start_time
        # for tag_id, (pos, cov) in sorted(landmarks.items()):
            # self.map_writer.writerow([
                # f"{t:.3f}",
                # self.lap,
                # tag_id,
                # f"{pos[0]:.4f}",
                # f"{pos[1]:.4f}",
                # f"{cov[0, 0]:.6f}",
                # f"{cov[0, 1]:.6f}",
                # f"{cov[1, 1]:.6f}",
            # ])
        # self.map_file.flush()
        # self.get_logger().info(f'Landmark map saved: lap {self.lap}, {len(landmarks)} tags')

    def wait_for_imu(self):
        self.get_logger().info('Waiting for IMU data...')

        while rclpy.ok() and not self.pose.have_imu:
            rclpy.spin_once(self, timeout_sec=0.05)
            self.drive.publish_motor(0.0, 0.0)
            time.sleep(0.02)

        self.get_logger().info('IMU data received.')


    # #Runs a rotation before start
    # def observe_environment_once(
        # self,
        # angular_speed: float = 0.5,
        # extra_angle: float = 0.2,
        # timeout: float = 20.0,
    # ):
        # """
        # Rotate in place for approximately one full turn to observe the environment.

        # angular_speed:
            # commanded angular velocity in rad/s.
            # Positive means CCW if your Drive convention follows standard yaw.
        # extra_angle:
            # rotate a little more than 2*pi to ensure full coverage.
        # timeout:
            # safety timeout in seconds.
        # """
        # self.get_logger().info(
            # f'Observing environment: rotating one full turn at {angular_speed:.2f} rad/s...'
        # )

        # # Let callbacks settle.
        # start_time = time.time()
        # start_yaw = self.pose.yaw
        # accumulated_yaw = 0.0
        # last_yaw = start_yaw

        # target_angle = 2.0 * math.pi + extra_angle

        # while rclpy.ok() and accumulated_yaw < target_angle:
            # now = time.time()
            # if now - start_time > timeout:
                # self.get_logger().warn(
                    # f'Environment observation timed out after {timeout:.1f} seconds. '
                    # f'Accumulated yaw={accumulated_yaw:.2f} rad'
                # )
                # break

            # # Process IMU / tag localization callbacks.
            # rclpy.spin_once(self, timeout_sec=0.02)

            # current_yaw = self.pose.yaw
            # dyaw = utils.wrap_to_pi(current_yaw - last_yaw)
            # accumulated_yaw += abs(dyaw)
            # last_yaw = current_yaw

            # # Rotate in place.
            # # If your robot turns the wrong direction, change angular_speed to -angular_speed.
            # self.drive.publish_motor(0.0, angular_speed)

            # self.log_pose()

            # time.sleep(0.02)

        # self.drive.stop_robot(0.5)

        # self.get_logger().info(
            # f'Environment observation complete. Accumulated yaw={accumulated_yaw:.2f} rad'
        # )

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
        # for _ in range(cfg.LOOPS):
        for loop_idx in range(cfg.LOOPS):
            self.get_logger().info(f'========== Loop {loop_idx + 1}/{cfg.LOOPS}: look around at start ==========')
            self.current_target = self.waypoints[0]
            # self.traj.look_around(cfg.SCAN_STEP_DEG)

            # Rotate once before starting this loop to observe the environment.
            # self.current_target = self.waypoints[0]
            # self.observe_environment_once()

            # # Optional: save landmark map after the observation spin.
            # self.log_landmarks()
            for i in range(1, len(self.waypoints)):
                if cfg.SCAN_AT_WAYPOINTS and i < len(self.waypoints) - 1:
                    self.traj.look_around(cfg.SCAN_STEP_DEG)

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

                # # back at the start point: one lap done, save the map
                # x_start, y_start, _ = self.waypoints[0]
                # if math.hypot(x1 - x_start, y1 - y_start) < 1e-6:
                    # self.lap += 1
                    # self.log_landmarks()

                # # final map (if the run did not end exactly on a lap)
                # x_start, y_start, _ = self.waypoints[0]
                # x_last, y_last, _ = self.waypoints[-1]
                # if math.hypot(x_last - x_start, y_last - y_start) >= 1e-6:
                    # self.log_landmarks()

                self.drive.stop_robot(1.0)
                self.get_logger().info('All waypoints completed.')

    def destroy_node(self):
        try:
            self.log_file.close()
            # self.map_file.close()
        except Exception:
            pass
        super().destroy_node()

def plan_waypoints(start=wm.START, goal=wm.GOAL):
    # plan from start to goal

    # get map rep
    rep = make_representation(cfg.REPRESENTATION).build()
    start_id, goal_id = rep.connect_start_goal(start[:2], goal[:2])

    # search map
    ids = make_search(cfg.SEARCH).search(rep, start_id, goal_id)
    if ids is None:
        raise RuntimeError(f"No path from {start} to {goal} with {cfg.REPRESENTATION}")

    # convert path to waypoints
    points = [rep.nodes[i] for i in ids]
    is_free = rep.segment_is_free if cfg.SMOOTH_PATH else None
    waypoints = Search.path_to_waypoints(points, start[2], goal[2], is_free)
    
    # save planned waypoints and representation
    stamp = time.strftime("%Y%m%d_%H%M%S")
    prefix = os.path.join(os.getcwd(), f"hw4_{cfg.REPRESENTATION}_{stamp}")

    with open(prefix + "_waypoints.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "theta"])
        writer.writerows(waypoints)

    # store edges
    edges = [(a, b) for a, neighbours in rep.edges.items() for b, _ in neighbours if a < b]
    with open(prefix + "_graph.json", "w") as f:
        json.dump({"nodes": rep.nodes, "edges": edges}, f)

    return waypoints

def plan_coverage(start=wm.START):
    # coverage path over the free area, starting from the start pose
    waypoints = make_filler(cfg.FILLER).waypoints(start)

    # save the planned waypoints
    stamp = time.strftime("%Y%m%d_%H%M%S")
    prefix = os.path.join(os.getcwd(), f"hw5_{cfg.FILLER}_{stamp}")
    with open(prefix + "_waypoints.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "theta"])
        writer.writerows(waypoints)

    return waypoints


# def read_waypoints_from_file(file_name: str = "hw3_combined.txt"):
    # path = file_name if os.path.isabs(file_name) else os.path.join(WAYPOINT_DIR, file_name)
    # waypoints = []

    # with open(path) as f:
        # for line in f:
            # line = line.strip()
            # if not line or line.startswith('#'):
                # continue
            # x, y, theta = (float(v) for v in line.split(','))
            # waypoints.append((x, y, theta))

    # return waypoints


def main(args=None):
    rclpy.init(args=args)

    # waypoints = read_waypoints_from_file("hw3_octagon.txt")
    # waypoints = plan_waypoints()
    waypoints = plan_coverage()
    # for wp in waypoints:
    #     print(wp)
    # return 

    # waypoints = utils.feet_to_meters(waypoints)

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