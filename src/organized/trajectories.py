import math
import time

import rclpy

from utils import wrap_to_pi
from pid import PID


class Trajectories:
    def __init__(self, node):
        self.node = node

        # turn tuning
        self.stopped_rate = 0.15 # rad/s
        self.yaw_tolerance = 0.18 # rad
        self.settle_time = 0.25 # s
        self.coast_time = 0.25 # s
        self.pause_time = 0.2 # s, pause between actions

        self.reengage_tolerance = 0.30 

        # how much pid can maximally correct for
        self.max_heading_correction = 0.12 * node.kinematics.omega_per_cmd
        # multiplying by omega_per_cmd puts corrections in rad/s
        self.drive_heading_pid = PID(
            kp=0.27 * node.kinematics.omega_per_cmd,
            ki=0.04 * node.kinematics.omega_per_cmd,
            kd=0.015 * node.kinematics.omega_per_cmd,
            output_limit=self.max_heading_correction,
            integral_limit=1.0,
        )

    def turn_to_heading(self, target_heading):
        """
        Turn in place to target_heading
        """
        node = self.node
        target_heading = wrap_to_pi(target_heading)

        node.get_logger().info(f'Turning to heading {target_heading:.3f} rad')

        stable_start = None
        braking = False
        settled = False
        last_time = time.time()

        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            now = time.time()
            dt = now - last_time
            last_time = now

            current_yaw = node.pose.yaw
            current_rate = node.pose.yaw_rate
            moving = abs(current_rate) > self.stopped_rate

            abs_error = wrap_to_pi(target_heading - current_yaw)

            if braking:
                # keep braking until stopped, then check if we are within tolerance
                turn_cmd = 0.0
                if not moving:
                    braking = False
                    settled = True
            else:
                threshold = self.reengage_tolerance if settled else self.yaw_tolerance
                predicted_yaw = wrap_to_pi(current_yaw + current_rate * self.coast_time)
                pred_error = wrap_to_pi(target_heading - predicted_yaw)
                if abs(pred_error) > threshold:
                    turn_cmd = math.copysign(node.kinematics.turn_cmd, pred_error)
                    settled = False
                else:
                    turn_cmd = 0.0
                    braking = True

            l, r = node.publish_motor(-turn_cmd, turn_cmd)
            v_actual, _ = node.kinematics.from_wheels(l, r)
            node.pose.update_position(v_actual, dt)

            node.get_logger().info(
                f'TURN target={target_heading:.3f}, '
                f'yaw={current_yaw:.3f}, '
                f'error={abs_error:.3f}, '
                f'cmd={turn_cmd:.3f}, '
                f'L={-turn_cmd:.3f}, R={turn_cmd:.3f}'
            )

            # settle if within tolerance, and not moving
            if not moving and abs(abs_error) < self.reengage_tolerance:
                if stable_start is None:
                    stable_start = now
                elif now - stable_start >= self.settle_time:
                    break
            else:
                stable_start = None

        node.stop_robot(self.pause_time)

    def drive_straight_with_heading_hold(self, distance, target_heading):
        """
        drive a given distance, estimate based on time spent moving
        """
        if distance <= 0.001:
            return

        node = self.node
        target_heading = wrap_to_pi(target_heading)

        speed = node.kinematics.forward_speed_mps
        drive_time = distance / speed

        self.drive_heading_pid.reset()

        node.get_logger().info(
            f'Driving distance={distance:.3f} m, '
            f'estimated time={drive_time:.2f} s, '
            f'holding heading={target_heading:.3f} rad'
        )

        start_time = time.time()
        last_time = start_time

        while rclpy.ok() and time.time() - start_time < drive_time:
            rclpy.spin_once(node, timeout_sec=0.01)

            now = time.time()
            dt = now - last_time
            last_time = now

            current_yaw = node.pose.yaw
            abs_error = wrap_to_pi(target_heading - current_yaw)

            omega_corr = self.drive_heading_pid.update(abs_error, dt)
            # Pos correction turns left: left slows, right speeds up.
            left_cmd, right_cmd = node.kinematics.to_wheels(speed, omega_corr)

            l, r = node.publish_motor(left_cmd, right_cmd)
            v_actual, _ = node.kinematics.from_wheels(l, r) # should be equal to forward_mps (unless clipped)
            node.pose.update_position(v_actual, dt)

            remaining = drive_time - (now - start_time)

            node.get_logger().info(
                f'DRIVE yaw={current_yaw:.3f}, '
                f'error={abs_error:.3f}, '
                f'omega_corr={omega_corr:.3f}, '
                f'L={left_cmd:.3f}, R={right_cmd:.3f}, '
                f't_remaining={remaining:.2f}'
            )

        node.stop_robot(self.pause_time)

    def turn_straight_final_turn(self, segment_heading, segment_distance, final_heading):
        # 1. Turn to face along the segment.
        self.turn_to_heading(segment_heading)

        # 2. Drive straight while holding that heading.
        self.drive_straight_with_heading_hold(segment_distance, segment_heading)

        # 3. Turn to the waypoint's required final heading, in case it isn't
        #    the direction of the next waypoint.
        self.turn_to_heading(final_heading)

    def quintic(self, segment_heading, segment_distance, final_heading):
        pass