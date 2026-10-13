#!/usr/bin/env python3

import math
import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from std_msgs.msg import Float32MultiArray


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
    Convert quaternion to yaw angle.
    """
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class WaypointFollower(Node):
    def __init__(self):
        super().__init__('waypoint_follower')

        # ----------------------------
        # Parameters
        # ----------------------------

        # Waypoints: x, y, theta
        self.waypoints = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 1.57),
            (2.0, 1.0, 0.0),
            (2.0, 2.0, -1.57),
            (1.0, 1.0, -0.78),
            (0.0, 0.0, 0.0),
        ]

        # Controller gains
        self.k_rho = 0.6
        self.k_alpha = 1.5
        self.k_beta = 1.2

        # Maximum metric velocities
        self.v_max = 0.25          # m/s
        self.omega_max = 1.0       # rad/s

        # Tolerances
        self.distance_tolerance = 0.05     # m
        self.angle_tolerance = 0.06        # rad

        # If heading error is large, rotate in place first
        self.rotate_in_place_threshold = 0.5   # rad

        # Robot geometry
        self.wheel_base = 0.16     # m, replace with calibrated value

        # Conversion from wheel linear velocity m/s to motor command.
        # You said we can assume metric calibration is done.
        # Example:
        #   motor_command = wheel_velocity_mps * self.mps_to_cmd
        #
        # You must replace this with your calibrated number.
        self.mps_to_cmd = 2.0

        # Motor command limit used by your motor_control node
        self.motor_cmd_max = 0.5

        # Current state
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.have_odom = False

        # Waypoint state
        self.current_wp_index = 0
        self.mode = 'go_to_position'

        # ROS interfaces
        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )

        self.motor_pub = self.create_publisher(
            Float32MultiArray,
            '/motor_commands',
            10
        )

        self.timer = self.create_timer(0.05, self.control_loop)

        self.get_logger().info('Waypoint follower started.')
        self.get_logger().info(f'Loaded {len(self.waypoints)} waypoints.')

    def odom_callback(self, msg):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        self.theta = yaw_from_quaternion(msg.pose.pose.orientation)
        self.have_odom = True

    def clip(self, value, low, high):
        return max(low, min(high, value))

    def publish_motor_command(self, left_cmd, right_cmd):
        left_cmd = self.clip(left_cmd, -self.motor_cmd_max, self.motor_cmd_max)
        right_cmd = self.clip(right_cmd, -self.motor_cmd_max, self.motor_cmd_max)

        msg = Float32MultiArray()
        msg.data = [float(left_cmd), float(right_cmd)]
        self.motor_pub.publish(msg)

    def stop_robot(self):
        self.publish_motor_command(0.0, 0.0)

    def velocity_to_motor_command(self, v, omega):
        """
        Convert unicycle command v, omega to left/right motor commands.
        v: linear velocity in m/s
        omega: angular velocity in rad/s
        """

        v_left = v - 0.5 * self.wheel_base * omega
        v_right = v + 0.5 * self.wheel_base * omega

        left_cmd = v_left * self.mps_to_cmd
        right_cmd = v_right * self.mps_to_cmd

        left_cmd = self.clip(left_cmd, -self.motor_cmd_max, self.motor_cmd_max)
        right_cmd = self.clip(right_cmd, -self.motor_cmd_max, self.motor_cmd_max)

        return left_cmd, right_cmd

    def control_loop(self):
        if not self.have_odom:
            self.stop_robot()
            self.get_logger().info('Waiting for odometry...')
            return

        if self.current_wp_index >= len(self.waypoints):
            self.stop_robot()
            self.get_logger().info('All waypoints completed.')
            return

        x_g, y_g, theta_g = self.waypoints[self.current_wp_index]

        dx = x_g - self.x
        dy = y_g - self.y

        rho = math.sqrt(dx * dx + dy * dy)
        theta_to_goal = math.atan2(dy, dx)
        alpha = wrap_to_pi(theta_to_goal - self.theta)

        # ----------------------------
        # Mode 1: go to waypoint position
        # ----------------------------
        if self.mode == 'go_to_position':
            if rho < self.distance_tolerance:
                self.stop_robot()
                self.mode = 'align_heading'
                self.get_logger().info(
                    f'Waypoint {self.current_wp_index} position reached. '
                    f'Now aligning heading.'
                )
                return

            # If heading error is large, rotate in place first
            if abs(alpha) > self.rotate_in_place_threshold:
                v = 0.0
                omega = self.k_alpha * alpha
            else:
                v = self.k_rho * rho
                omega = self.k_alpha * alpha

            v = self.clip(v, 0.0, self.v_max)
            omega = self.clip(omega, -self.omega_max, self.omega_max)

            left_cmd, right_cmd = self.velocity_to_motor_command(v, omega)
            self.publish_motor_command(left_cmd, right_cmd)

            self.get_logger().info(
                f'WP {self.current_wp_index}: '
                f'rho={rho:.3f}, alpha={alpha:.3f}, '
                f'v={v:.3f}, omega={omega:.3f}, '
                f'L={left_cmd:.3f}, R={right_cmd:.3f}'
            )

        # ----------------------------
        # Mode 2: align to desired final heading
        # ----------------------------
        elif self.mode == 'align_heading':
            beta = wrap_to_pi(theta_g - self.theta)

            if abs(beta) < self.angle_tolerance:
                self.stop_robot()
                self.get_logger().info(
                    f'Waypoint {self.current_wp_index} completed: '
                    f'x={x_g:.2f}, y={y_g:.2f}, theta={theta_g:.2f}'
                )

                self.current_wp_index += 1
                self.mode = 'go_to_position'
                return

            v = 0.0
            omega = self.k_beta * beta
            omega = self.clip(omega, -self.omega_max, self.omega_max)

            left_cmd, right_cmd = self.velocity_to_motor_command(v, omega)
            self.publish_motor_command(left_cmd, right_cmd)

            self.get_logger().info(
                f'WP {self.current_wp_index} heading align: '
                f'beta={beta:.3f}, omega={omega:.3f}, '
                f'L={left_cmd:.3f}, R={right_cmd:.3f}'
            )


def main(args=None):
    rclpy.init(args=args)

    node = WaypointFollower()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()