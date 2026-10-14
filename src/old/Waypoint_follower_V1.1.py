#!/usr/bin/env python3

import math
import time

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Imu
from std_msgs.msg import Float32MultiArray

import os
from collections.abc import Callable

Trajectory = Callable[[float, float, float], None]


def clip(value, low, high):
    return max(low, min(high, value))


def wrap_to_pi(angle):
    """
    Wrap angle to [-pi, pi].
    """
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def yaw_from_quaternion(q):
    """
    Convert quaternion to yaw in radians.
    """
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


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
    def __init__(self, waypoints: list[tuple[float, float, float]] | None = None):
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
        #     left : right = 1 : 0.45
        #
        # publish_wheels(left, right) will apply:
        #     left_motor  = left  * self.left_forward_scale
        #     right_motor = right * self.right_forward_scale
        self.left_forward_scale = 1.0
        self.right_forward_scale = 0.47

        # Base command for driving forward.
        # Because motor_control.py clips to [-0.5, 0.5], keep this modest.
        self.base_forward_cmd = 0.3

        # Estimated real forward speed when using the above base command.
        # Max speed should be around 1.25 m/s, depending on floor material and battery voltage.
        self.forward_speed_mps = 0.250

        # Maximum motor command.
        self.motor_cmd_max = 0.5

        # ----------------------------
        # Turning calibration
        # ----------------------------

        # Pure turning base limit.
        # PID output will be clipped to this.
        self.max_turn_cmd = 0.22
        self.min_turn_cmd = 0.10

        self.left_turn_scale = 1.0
        self.right_turn_scale = 1.0


        # How long turns generally continue due to inertia/overshoot.
        self.coast_time = 0.2

        # During straight driving, heading correction is usually smaller.
        self.max_heading_correction = 0.12

        # ----------------------------
        # PID controllers
        # ----------------------------

        # PID for turning in place.
        self.turn_pid = PID(
            kp=0.3,
            ki=0.0,
            kd=0.02,
            output_limit=self.max_turn_cmd,
            integral_limit=1.0
        )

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
        self.yaw_tolerance = 0.05       # rad, about 2.9 degrees
        self.settle_time = 0.25         # seconds

        # Extra pause between actions.
        self.pause_time = 0.2

        # ----------------------------
        # Logging rate limit
        # ----------------------------
        # Do not print control logs every 20 ms.
        # Print DRIVE/TURN debug logs every 0.5 seconds instead.
        self.log_interval = 0.5
        self.last_drive_log_time = 0.0
        self.last_turn_log_time = 0.0

        # ----------------------------
        # IMU yaw state
        # ----------------------------
        self.yaw = 0.0            # rad, heading = 0 by default
        self.yaw_rate = 0.0       # rad/s
        self.gyro_bias = -0.35    # assumed constant bias, from tests
        self.last_imu_t = None
        self.have_imu = False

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
        """
        left/right are equal-effective wheel speeds.
        The scales convert them to actual motor commands.
        """
        self.publish_motor(
            left * self.left_forward_scale,
            right * self.right_forward_scale
        )

    def publish_turn(self, left, right):
        self.publish_motor(
            left * self.left_turn_scale,
            right * self.right_turn_scale
        )


    def imu_callback(self, msg):
        # raw = yaw_from_quaternion(msg.orientation)
        # Use raw gyro since it appears to be more accurate.
        raw = msg.angular_velocity.z
        t = msg.header.stamp.sec + (msg.header.stamp.nanosec * 1e-9)

        if self.last_imu_t is None:
            self.last_imu_t = t
            self.have_imu = True
            return

        dt = t - self.last_imu_t
        self.last_imu_t = t

        if not (0.0 < dt < 0.2):
            return

        # Convert angular velocity to rad/s and integrate yaw.
        self.yaw_rate = math.radians(raw - self.gyro_bias)
        self.yaw = wrap_to_pi(self.yaw + self.yaw_rate * dt)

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

    def turn_to_heading(self, target_heading):
        """
        Turn in place to target_heading using IMU yaw PID.
        target_heading is relative to initial robot heading.
        Unit: radians.
        """
        target_heading = wrap_to_pi(target_heading)

        self.turn_pid.reset()

        self.get_logger().info(
            f'Turning to heading {target_heading:.3f} rad'
        )

        stable_start = None
        last_time = time.time()

        # Reset turn log timer so the first TURN log prints immediately.
        self.last_turn_log_time = 0.0

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.01)

            now = time.time()
            dt = now - last_time
            last_time = now

            current_yaw = self.yaw

            # Predicted yaw after coasting.
            predicted_yaw = wrap_to_pi(
                current_yaw + self.yaw_rate * self.coast_time
            )

            error = wrap_to_pi(target_heading - predicted_yaw)

            turn_correction = self.turn_pid.update(error, dt)

            if abs(error) > self.yaw_tolerance:
                turn_correction = math.copysign(
                    max(abs(turn_correction), self.min_turn_cmd),
                    turn_correction
                )

            # Positive error -> turn left:
            # left wheel backward, right wheel forward.
            left_cmd = -turn_correction
            right_cmd = turn_correction

            self.publish_turn(left_cmd, right_cmd)

            # Print TURN debug info only every self.log_interval seconds.
            if now - self.last_turn_log_time > self.log_interval:
                self.get_logger().info(
                    f'TURN target={target_heading:.3f}, '
                    f'yaw={current_yaw:.3f}, '
                    f'predicted_yaw={predicted_yaw:.3f}, '
                    f'error={error:.3f}, '
                    f'cmd={turn_correction:.3f}, '
                    f'L={left_cmd:.3f}, R={right_cmd:.3f}'
                )
                self.last_turn_log_time = now

            if abs(error) < self.yaw_tolerance:
                if stable_start is None:
                    stable_start = now
                elif now - stable_start >= self.settle_time:
                    break
            else:
                stable_start = None

            time.sleep(0.02)

        self.stop_robot(self.pause_time)

    def drive_straight_with_heading_hold(self, distance, target_heading):
        """
        Drive a given distance using time-based distance estimate.
        Heading is controlled by IMU PID.

        distance:
            meters

        target_heading:
            radians, relative to initial yaw
        """
        if distance <= 0.001:
            return

        target_heading = wrap_to_pi(target_heading)

        drive_time = distance / self.forward_speed_mps

        self.drive_heading_pid.reset()

        self.get_logger().info(
            f'Driving distance={distance:.3f} m, '
            f'estimated time={drive_time:.2f} s, '
            f'holding heading={target_heading:.3f} rad'
        )

        start_time = time.time()
        last_time = start_time

        # Reset drive log timer so the first DRIVE log prints immediately.
        self.last_drive_log_time = 0.0

        while rclpy.ok() and time.time() - start_time < drive_time:
            rclpy.spin_once(self, timeout_sec=0.01)

            now = time.time()
            dt = now - last_time
            last_time = now

            current_yaw = self.yaw
            error = wrap_to_pi(target_heading - current_yaw)

            correction = self.drive_heading_pid.update(error, dt)

            # Positive correction should turn robot left:
            # left decreases, right increases.
            left_cmd = self.base_forward_cmd - correction
            right_cmd = self.base_forward_cmd + correction

            self.publish_wheels(left_cmd, right_cmd)

            remaining = drive_time - (now - start_time)

            # Print DRIVE debug info only every self.log_interval seconds.
            if now - self.last_drive_log_time > self.log_interval:
                self.get_logger().info(
                    f'DRIVE yaw={current_yaw:.3f}, '
                    f'error={error:.3f}, '
                    f'corr={correction:.3f}, '
                    f'L={left_cmd:.3f}, R={right_cmd:.3f}, '
                    f't_remaining={remaining:.2f}'
                )
                self.last_drive_log_time = now

            time.sleep(0.02)

        self.stop_robot(self.pause_time)

    def turn_straight_final_turn(
        self,
        segment_heading,
        segment_distance,
        final_heading
    ):
        # 1. Turn to the direction of the segment.
        self.turn_to_heading(segment_heading)

        # 2. Drive straight while holding segment heading.
        self.drive_straight_with_heading_hold(
            segment_distance,
            segment_heading
        )

        # 3. At the waypoint, turn to the desired final waypoint heading.
        # In case the desired final state is not facing the next waypoint.
        self.turn_to_heading(final_heading)

    def quintic(self, segment_heading, segment_distance, final_heading):
        pass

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
    file_path = os.path.join(os.path.dirname(__file__), file_name)

    with open(file_path, 'r') as f:
        waypoints = []

        for line in f:
            line = line.strip()

            if line and not line.startswith('#'):
                x, y, theta = map(float, line.split(","))
                waypoints.append((x, y, theta))

        return waypoints


def main(args=None):
    rclpy.init(args=args)

    node = IMUWaypointFollower(
        waypoints=read_waypoints_from_file('test_waypoints.txt')
    )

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