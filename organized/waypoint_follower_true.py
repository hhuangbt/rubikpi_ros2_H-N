#!/usr/bin/env python3

import math
import time

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Imu
from std_msgs.msg import Float32MultiArray

import os
from collections.abc import Callable

import utils, pid, localization, kinematics, trajectories

Trajectory = Callable[[float, float, float], None]
class PID:
    """
    Simple PID controller.
    """

    def __init__(self, kp, ki, kd, output_limit=None, integral_limit=None):
        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.output_limit = output_limit
        self.integral_limit = integral_limit

        self.previous_error = 0.0
        self.integral = 0.0
        self.first_run = True

    def reset(self):
        self.previous_error = 0.0
        self.integral = 0.0
        self.first_run = True

    def update(self, error, dt):
        if dt <= 0.0:
            return 0.0

        self.integral += error * dt

        if self.integral_limit is not None:
            self.integral = max(
                -self.integral_limit,
                min(self.integral_limit, self.integral)
            )

        if self.first_run:
            derivative = 0.0
            self.first_run = False
        else:
            derivative = (error - self.previous_error) / dt

        output = (
            self.kp * error +
            self.ki * self.integral +
            self.kd * derivative
        )

        if self.output_limit is not None:
            output = max(-self.output_limit, min(self.output_limit, output))

        self.previous_error = error

        return output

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

        # ----------------------------
        # Motor command calibration
        # ----------------------------

        # We observed that straight motion requires:
        #     left : right = 1 : 0.5
        #
        # So the forward command will be:
        #     left_forward_cmd  = base_cmd * 1.0
        #     right_forward_cmd = base_cmd * 0.5
        self.left_forward_scale = 1.0
        self.right_forward_scale = 0.645

        # Base command for driving forward.
        # Because motor_control.py clips to [-0.5, 0.5], keep this modest.
        self.base_forward_cmd = 0.3

        # Estimated real forward speed when using the above base command
        
        # max speed should be 1.25 m/s, depends on floor material and battery voltage.
        # maybe can read battery voltage and adjust speed accordingly?
        self.forward_speed_mps = 0.2795

        # Maximum motor command.
        self.motor_cmd_max = 0.5

        # ----------------------------
        # Turning calibration
        # ----------------------------

        # Pure turning base limit.
        # PID output will be clipped to this.
        # self.max_turn_cmd = 0.48
        self.turn_cmd = 0.42  

        # During straight driving, heading correction is usually smaller.
        self.max_heading_correction = 0.12

        # ----------------------------
        # PID controllers
        # ----------------------------

        # PID for turning in place.
        # self.turn_pid = PID(
        #     kp=0.3,
        #     ki=0.02,
        #     kd=0.0,
        #     output_limit=self.max_turn_cmd,
        #     integral_limit=1.0
        # )

        # PID for keeping heading while driving straight.
        self.drive_heading_pid = PID(
            kp=0.27,
            ki=0.0,
            kd=0.015,
            output_limit=self.max_heading_correction,
            integral_limit=1.0
        )

        # ----------------------------
        # Tolerances
        # ----------------------------
        self.stopped_rate = 0.15
        self.yaw_tolerance = 0.18      # rad
        self.settle_time = 0.25         # seconds

        # Extra pause between actions.
        self.pause_time = 0.2

        # ----------------------------
        # IMU yaw state
        # ----------------------------
        self.yaw = 0.0            # rad (heading = 0 by default)
        self.yaw_rate = 0.0       # rad/s (interpolate yaw change over time)
        self.gyro_bias = -0.36      # assumed constant bias, from tests
        self.last_imu_t = None
        self.have_imu = False
        self.coast_time = 0.25    # sec

        # ----------------------------
        # Kinematic Model Dims
        # ----------------------------

        self.wheel_diam = 7.5 # cm
        self.track_width = 12.5 # cm
        self.usable_track_width = 18 # cm (larger due to wheel slippage)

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
            f'Forward calibration: left_scale={self.left_forward_scale}, '
            f'right_scale={self.right_forward_scale}, '
            f'base_forward_cmd={self.base_forward_cmd}'
        )

    def publish_wheels(self, left, right):
        """left/right are equal-effective wheel speeds; scales convert to motor commands."""
        self.publish_motor(left * self.left_forward_scale, right * self.right_forward_scale)


    def publish_motor(self, left_cmd, right_cmd):
        left_cmd = clip(left_cmd, -self.motor_cmd_max, self.motor_cmd_max)
        right_cmd = clip(right_cmd, -self.motor_cmd_max, self.motor_cmd_max)

        msg = Float32MultiArray()
        msg.data = [float(left_cmd), float(right_cmd)]
        self.motor_pub.publish(msg)

    def stop_robot(self, duration=0.3):
        """
        Publish stop commands repeatedly for duration seconds.
        This avoids the motor controller timeout and ensures stop command is sent.
        """
        start = time.time()

        while rclpy.ok() and time.time() - start < duration:
            rclpy.spin_once(self, timeout_sec=0.01)
            self.publish_motor(0.0, 0.0)
            time.sleep(0.02)

    def wait_for_imu(self):
        self.get_logger().info('Waiting for IMU data...')

        while rclpy.ok() and not self.have_imu:
            rclpy.spin_once(self, timeout_sec=0.05)
            self.publish_motor(0.0, 0.0)
            time.sleep(0.02)

        self.get_logger().info('IMU data received.')


    def run_waypoints(self, trajectory: Trajectory | None = None):
        if trajectory is None:
            trajectory = self.turn_straight_final_turn
        self.wait_for_imu()
        self.stop_robot(0.5)

        self.get_logger().info('Starting waypoint traversal.')

        # Start at waypoint 0, move toward waypoint 1, then waypoint 2, etc.
        for i in range(1, len(self.waypoints)):
            x0, y0, theta0 = self.waypoints[i - 1]
            x1, y1, theta1 = self.waypoints[i]

            dx = x1 - x0
            dy = y1 - y0

            segment_distance = math.sqrt(dx * dx + dy * dy)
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

            trajectory(segment_heading, segment_distance, theta1)

        self.stop_robot(1.0)
        self.get_logger().info('All waypoints completed.')


def read_waypoints_from_file(file_name: str):
    with open(os.path.join(os.path.dirname(__file__), file_name), 'r') as f:
        waypoints = []
        for line in f:
            if line.strip() and not line.startswith('#'):
                x, y, theta = map(float, line.split(","))
                waypoints.append((x, y, theta))
        return waypoints
    return None

def main(args=None):
    rclpy.init(args=args)

    # node = IMUWaypointFollower(waypoints=read_waypoints_from_file('waypoint_tests/turn_test.txt'))
    node = IMUWaypointFollower(waypoints=read_waypoints_from_file('waypoint_tests/Drive_test.txt'))

    try:
        node.run_waypoints()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot(0.5)
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()