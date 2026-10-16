import math
import time

import rclpy

from waypoint_follower.utils import wrap_to_pi, clip
from waypoint_follower.pid import PID

class Trajectories:
    def __init__(self, node):
        self.node = node

        self.pause_time = 0.2 # s, pause between actions

        # turn tuning
        self.stopped_rate = 0.15 # rad/s
        self.yaw_tolerance = 0.1 # rad
        self.settle_time = 0.25 # s
        self.coast_time = 1.00 # s

        self.approach_angle = 1 # rad
        self.crawl_cmd = 0.2 # slow down as you get close to target

        self.overshoot_margin = 0.3 # rad
        self.brake_cmd = 0.35    # counter-pulse magnitude, start at turn_cmd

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

        # drive to pose tunings
        self.k_rho = 0.5
        self.k_alpha = 1.5
        self.k_beta = -0.6
    
        self.rho_tolerance = 0.05 # m
        self.pose_timeout = 10
        self.v_max = 0.4 # m/s
        self.v_min = 0.3 # m/s
        self.omega_max = 0.45 # rad/s

        # self.reverse_enter = math.pi / 2 + 0.2
        # self.reverse_exit  = math.pi / 2 - 0.2

        self.prealign_tolerance = 0.3 # how much rad we're willing to let beta correct for

    def turn_to_heading(self, target_heading):
        """
        Turn in place to target_heading
        """
        node = self.node
        target_heading = wrap_to_pi(target_heading)
        stable_start = None
        last_time = time.time()

        node.get_logger().info(f'Turning to heading {target_heading:.3f} rad')

        initial_error = wrap_to_pi(target_heading - node.pose.yaw)
        if abs(initial_error) > self.overshoot_margin + self.yaw_tolerance:
            target_heading = wrap_to_pi(target_heading - math.copysign(self.overshoot_margin, initial_error))

        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            now = time.time()
            dt = now - last_time
            last_time = now

            current_yaw = node.pose.yaw
            current_rate = node.pose.yaw_rate
            moving = abs(current_rate) > self.stopped_rate

            error = wrap_to_pi(target_heading - current_yaw)

            lead = current_rate * self.coast_time if moving else 0.0
            predicted_yaw = wrap_to_pi(current_yaw + lead)
            pred_error = wrap_to_pi(target_heading - predicted_yaw)

            if abs(error) > self.approach_angle:
                cmd_mag = node.kinematics.turn_cmd
            else:
                cmd_mag = self.crawl_cmd

            not_reached = abs(error) > self.yaw_tolerance
            not_predicted_reached = error * pred_error > 0
            if not_reached and not_predicted_reached:
                turn_cmd = math.copysign(cmd_mag, error)
            elif moving:
                # Target reached but still rotating. Zero duty cycle only
                # freewheels, so counter-torque against the current spin
                # until the gyro says the rotation is dead.
                turn_cmd = math.copysign(self.brake_cmd, -current_rate)
            else:
                turn_cmd = 0.0

            l, r = node.publish_motor(-turn_cmd, turn_cmd)
            v_actual, _ = node.kinematics.from_wheels(l, r)
            node.pose.update_position(v_actual, dt)

            node.get_logger().info(
                f'TURN target={target_heading:.3f}, yaw={current_yaw:.3f}, '
                f'err={error:.3f}, pred={pred_error:.3f}, '
                f'rate={current_rate:.2f}, cmd={turn_cmd:.3f}'
            )

            if not moving and abs(error) < self.yaw_tolerance:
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

    def turn_straight_final_turn(self, goal_x, goal_y, goal_theta):
        node = self.node
        dx = goal_x - node.pose.x
        dy = goal_y - node.pose.y
        # calculate segment distance
        distance = math.hypot(dx, dy)
        # and angle to turn to
        heading = math.atan2(dy, dx)

        if distance > 0.01: # within a cm
            # face the waypoint
            self.turn_to_heading(heading)
            # drive to waypoint
            self.drive_straight_with_heading_hold(distance, heading) 

        # adjust for final heading needed
        self.turn_to_heading(goal_theta)

    def drive_to_pose(self, goal_x, goal_y, goal_theta):
        node = self.node
        kin = node.kinematics
        last_time = time.time()

        node.get_logger().info(
            f'Driving to pose ({goal_x:.2f}, {goal_y:.2f}, {goal_theta:.2f})')

        best_rho = float('inf')
        start = time.time()

        reverse = False

        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            now = time.time()
            dt = now - last_time
            last_time = now

            dx = goal_x - node.pose.x
            dy = goal_y - node.pose.y
            rho = math.hypot(dx, dy)
            # we are close enough to goal waypoint
            if rho < self.rho_tolerance:
                break
            if rho > best_rho + self.rho_tolerance:     # orbiting or diverging
                node.get_logger().warn(f'Giving up: rho rising ({rho:.2f} > best {best_rho:.2f})')
                break
            if time.time() - start > self.pose_timeout: # out of time
                node.get_logger().warn(f'Timeout at rho={rho:.2f}')
                break
            best_rho = min(best_rho, rho)

            bearing = math.atan2(dy, dx)

            # angle change needed to reach bearing
            alpha = wrap_to_pi(bearing - node.pose.yaw)
            # final pose angle with regards to bearing to take
            beta = wrap_to_pi(goal_theta - bearing)

            # if goal is behind in world frame, reverse all motor actions to go backwards
            # but also prevent chattering back-and-forth if target gets to directly sideways of robot
            # if reverse:
            #     reverse = abs(alpha) > self.reverse_exit
            # else:
            #     reverse = abs(alpha) > self.reverse_enter

            # if reverse:
            #     alpha = wrap_to_pi(alpha + math.pi)
            #     beta = wrap_to_pi(beta + math.pi)

            # forward velocity
            v = self.k_rho * rho
            # angular velocity
            omega = self.k_alpha * alpha + self.k_beta * beta

            v = clip(v, self.v_min, self.v_max)
            # if reverse:
            #     v = -v
            omega = clip(omega, -self.omega_max, self.omega_max)

            left_cmd, right_cmd = kin.to_wheels(v, omega)
            l, r = node.publish_motor(left_cmd, right_cmd)
            v_actual, _ = kin.from_wheels(l, r)
            node.pose.update_position(v_actual, dt)

            node.get_logger().info(
                f'POSE x={node.pose.x:.2f}, y={node.pose.y:.2f}, '
                f'rho={rho:.3f}, alpha={alpha:.3f}, beta={beta:.3f}, '
                f'v={v:.3f}, w={omega:.3f}, L={l:.3f}, R={r:.3f}'
            )

        node.stop_robot(self.pause_time)
        
    def drive_to_pose_final_turn(self, goal_x, goal_y, goal_theta):
        node = self.node
        bearing = math.atan2(goal_y - node.pose.y, goal_x - node.pose.x)

        # if its too difficult to get to, just turn directly at goal
        if abs(wrap_to_pi(bearing - node.pose.yaw)) > self.prealign_tolerance:
            self.turn_to_heading(bearing)
        self.drive_to_pose(goal_x, goal_y, goal_theta)
        self.turn_to_heading(goal_theta)

    def quintic(self, segment_heading, segment_distance, final_heading):
        pass