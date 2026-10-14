#!/usr/bin/env python3

import math
import time
import os

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Float32MultiArray
from collections.abc import Callable

Trajectory = Callable[[float, float, float], None]


def clip(value, low, high):
    return max(low, min(high, value))


def wrap_to_pi(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


class PID:
    def __init__(self, kp, ki, kd, output_limit=None, integral_limit=None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = output_limit
        self.integral_limit = integral_limit
        self.reset()

    def reset(self):
        self.previous_error = 0.0
        self.integral = 0.0
        self.first_run = True

    def update(self, error, dt):
        if dt <= 0.0:
            return 0.0

        self.integral += error * dt

        if self.integral_limit is not None:
            self.integral = clip(
                self.integral,
                -self.integral_limit,
                self.integral_limit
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
            output = clip(output, -self.output_limit, self.output_limit)

        self.previous_error = error
        return output


class IMUWaypointFollower(Node):
    def __init__(self, waypoints=None):
        super().__init__('imu_waypoint_follower')

        self.waypoints = waypoints or [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 1.57),
            (2.0, 1.0, 0.0),
        ]

        # Forward calibration
        self.left_forward_scale = 1.0
        self.right_forward_scale = 0.47
        self.base_forward_cmd = 0.3
        self.forward_speed_mps = 0.250
        self.motor_cmd_max = 0.5

        # Turn calibration
        self.turn_fast_left_abs = 0.50
        self.turn_fast_right_abs = 0.50

        self.turn_slow_left_abs = 0.28
        self.turn_slow_right_abs = 0.28


        self.slow_turn_error = 0.35


        self.max_turn_time = 8.0

        self.coast_time = 0.15
        self.max_heading_correction = 0.12

        self.drive_heading_pid = PID(
            0.27,
            0.0,
            0.015,
            self.max_heading_correction,
            1.0
        )

        self.yaw_tolerance = 0.05
        self.settle_time = 0.25
        self.pause_time = 0.2
        self.log_interval = 0.5
        self.last_drive_log_time = 0.0
        self.last_turn_log_time = 0.0

        self.yaw = 0.0
        self.yaw_rate = 0.0

        self.gyro_bias = -0.35
        self.imu_gyro_is_degrees_per_second = True

        self.last_imu_t = None
        self.have_imu = False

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
        self.get_logger().info(
            f'Forward scale L={self.left_forward_scale}, '
            f'R={self.right_forward_scale}'
        )
        self.get_logger().info(
            f'Turn fast L={self.turn_fast_left_abs}, '
            f'R={self.turn_fast_right_abs}; '
            f'Turn slow L={self.turn_slow_left_abs}, '
            f'R={self.turn_slow_right_abs}'
        )

    def imu_callback(self, msg):
        raw = msg.angular_velocity.z
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        if self.last_imu_t is None:
            self.last_imu_t = t
            self.have_imu = True
            return

        dt = t - self.last_imu_t
        self.last_imu_t = t

        if not 0.0 < dt < 0.2:
            return

        raw -= self.gyro_bias

        if self.imu_gyro_is_degrees_per_second:
            self.yaw_rate = math.radians(raw)
        else:
            self.yaw_rate = raw

        self.yaw = wrap_to_pi(self.yaw + self.yaw_rate * dt)

    def publish_motor(self, left_cmd, right_cmd):
        msg = Float32MultiArray()
        msg.data = [
            float(clip(left_cmd, -self.motor_cmd_max, self.motor_cmd_max)),
            float(clip(right_cmd, -self.motor_cmd_max, self.motor_cmd_max))
        ]
        self.motor_pub.publish(msg)

    def publish_wheels(self, left, right):
        actual_left = left * self.left_forward_scale
        actual_right = right * self.right_forward_scale
        self.publish_motor(actual_left, actual_right)
        return actual_left, actual_right

    def stop_robot(self, duration=0.3):
        start = time.time()

        while rclpy.ok() and time.time() - start < duration:
            try:
                rclpy.spin_once(self, timeout_sec=0.01)
            except Exception:
                break

            self.publish_motor(0.0, 0.0)
            time.sleep(0.02)

    def wait_for_imu(self):
        self.get_logger().info('Waiting for IMU data...')

        while rclpy.ok() and not self.have_imu:
            rclpy.spin_once(self, timeout_sec=0.05)
            self.publish_motor(0.0, 0.0)
            time.sleep(0.02)

        self.get_logger().info('IMU data received.')

    def compute_turn_command(self, error):
        error = wrap_to_pi(error)

        if abs(error) < self.slow_turn_error:
            left_abs = self.turn_slow_left_abs
            right_abs = self.turn_slow_right_abs
        else:
            left_abs = self.turn_fast_left_abs
            right_abs = self.turn_fast_right_abs

        if error > 0:
            left_cmd = -left_abs
            right_cmd = right_abs
        else:
            left_cmd = left_abs
            right_cmd = -right_abs

        return left_cmd, right_cmd

    def turn_to_heading(self, target_heading):
        target_heading = wrap_to_pi(target_heading)

        self.get_logger().info(f'Turning to heading {target_heading:.3f} rad')

        stable_start = None
        turn_start = time.time()
        self.last_turn_log_time = 0.0

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.01)

            now = time.time()

            current_yaw = wrap_to_pi(self.yaw)

            predicted_yaw = wrap_to_pi(
                current_yaw + self.yaw_rate * self.coast_time
            )

            current_yaw = wrap_to_pi(self.yaw)
            error = wrap_to_pi(target_heading - current_yaw)

            if now - turn_start > self.max_turn_time:
                self.get_logger().warn(
                    f'Turn timeout: target={target_heading:.3f}, '
                    f'yaw={current_yaw:.3f}, '
                    f'predicted_yaw={predicted_yaw:.3f}, '
                    f'error={error:.3f}'
                )
                break

            if abs(error) < self.yaw_tolerance:
                self.publish_motor(0.0, 0.0)

                if stable_start is None:
                    stable_start = now
                elif now - stable_start >= self.settle_time:
                    break

                time.sleep(0.02)
                continue

            stable_start = None

            left_cmd, right_cmd = self.compute_turn_command(error)
            self.publish_motor(left_cmd, right_cmd)

            if now - self.last_turn_log_time > self.log_interval:
                self.get_logger().info(
                    f'TURN target={target_heading:.3f}, '
                    f'yaw={current_yaw:.3f}, '
                    f'predicted={predicted_yaw:.3f}, '
                    f'error={error:.3f}, '
                    f'L={left_cmd:.3f}, R={right_cmd:.3f}'
                )
                self.last_turn_log_time = now

            time.sleep(0.02)

        self.stop_robot(self.pause_time)
    def drive_straight_with_heading_hold(self, distance, target_heading):
        if distance <= 0.001:
            return

        target_heading = wrap_to_pi(target_heading)
        drive_time = distance / self.forward_speed_mps
        self.drive_heading_pid.reset()

        self.get_logger().info(
            f'Driving {distance:.3f} m, time={drive_time:.2f} s, '
            f'heading={target_heading:.3f}'
        )

        start_time = time.time()
        last_time = start_time
        self.last_drive_log_time = 0.0

        while rclpy.ok() and time.time() - start_time < drive_time:
            rclpy.spin_once(self, timeout_sec=0.01)

            now = time.time()
            dt = now - last_time
            last_time = now

            error = wrap_to_pi(target_heading - self.yaw)
            correction = self.drive_heading_pid.update(error, dt)

            left_cmd = self.base_forward_cmd - correction
            right_cmd = self.base_forward_cmd + correction

            actual_left, actual_right = self.publish_wheels(left_cmd, right_cmd)

            if now - self.last_drive_log_time > self.log_interval:
                remaining = drive_time - (now - start_time)
                self.get_logger().info(
                    f'DRIVE yaw={self.yaw:.3f}, '
                    f'error={error:.3f}, '
                    f'corr={correction:.3f}, '
                    f'L={actual_left:.3f}, R={actual_right:.3f}, '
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
        self.turn_to_heading(segment_heading)
        self.drive_straight_with_heading_hold(segment_distance, segment_heading)
        self.turn_to_heading(final_heading)

    def run_waypoints(self, trajectory: Trajectory | None = None):
        trajectory = trajectory or self.turn_straight_final_turn

        self.wait_for_imu()
        self.stop_robot(0.5)

        self.get_logger().info('Starting waypoint traversal.')

        for i in range(1, len(self.waypoints)):
            x0, y0, _ = self.waypoints[i - 1]
            x1, y1, theta1 = self.waypoints[i]

            dx = x1 - x0
            dy = y1 - y0

            segment_distance = math.sqrt(dx * dx + dy * dy)
            segment_heading = wrap_to_pi(math.atan2(dy, dx))
            theta1 = wrap_to_pi(theta1)

            self.get_logger().info(f'========== Segment {i} ==========')
            self.get_logger().info(
                f'distance={segment_distance:.3f}, '
                f'segment_heading={segment_heading:.3f}, '
                f'final_heading={theta1:.3f}'
            )

            trajectory(segment_heading, segment_distance, theta1)

        self.stop_robot(1.0)
        self.get_logger().info('All waypoints completed.')


def read_waypoints_from_file(file_name):
    file_path = os.path.join(os.path.dirname(__file__), file_name)
    waypoints = []

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()

            if line and not line.startswith('#'):
                x, y, theta = map(float, line.split(','))
                waypoints.append((x, y, theta))

    return waypoints


def main(args=None):
    rclpy.init(args=args)

    node = IMUWaypointFollower(
        waypoints=read_waypoints_from_file('/home/ubuntu/rubikpi_ros2_H-N/waypoint_tests/square_test.txt')
    )

    try:
        node.run_waypoints()
    except KeyboardInterrupt:
        print('\nKeyboardInterrupt received. Stopping robot...')
    finally:
        if rclpy.ok():
            node.stop_robot(0.5)

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()