import math
import time

import rclpy

from waypoint_follower.utils import wrap_to_pi, clip
from waypoint_follower.pid import PID


class TrajectoriesHW2:
    """
    Closed-loop waypoint controller for HW2.

    This controller uses the fused pose estimate stored in node.pose.
    The pose is updated by:
      - IMU yaw integration
      - dead reckoning from motor commands
      - AprilTag visual localization through node.update_visual_localization()
    """

    def __init__(self, node):
        self.node = node

        self.pause_time = 0.2

        # ----------------------------
        # Turn tuning
        # ----------------------------
        self.stopped_rate = 0.15
        self.yaw_tolerance = 0.175
        self.settle_time = 0.25
        self.coast_time = 0.10
        self.turn_timeout = 8.0

        # Turn PID gives smoother turns than bang-bang turning.
        self.turn_pid = PID(
            kp=1.2,
            ki=0.0,
            kd=0.08,
            output_limit=0.45,
            integral_limit=0.5,
        )

        self.min_turn_omega = 0.30
        self.max_turn_omega = 0.45

        # ----------------------------
        # Drive-to-pose tuning
        # ----------------------------
        self.rho_tolerance = 0.05
        self.yaw_final_tolerance = 0.15
        self.pose_timeout = 10.0

        self.k_rho = 0.65
        self.k_alpha = 1.4
        self.k_beta = -0.45

        self.v_max = 0.35
        self.v_min = 0.12
        self.omega_max = 0.55

        # If the target is too far to the side/back, pre-align first.
        self.prealign_tolerance = 0.6

        # Command smoothing.
        self.last_v_cmd = 0.0
        self.last_omega_cmd = 0.0
        self.max_v_step = 0.08
        self.max_omega_step = 0.08

        # If visual pose is not available, the robot still uses dead reckoning.
        self.visual_update_period = 0.02
        self.last_visual_update_time = 0.0
        self.vision_applied = False

    def update_feedback(self):
        """
        Spin ROS callbacks and update visual localization if available.

        This should be called in every control loop.
        """
        node = self.node
        rclpy.spin_once(node, timeout_sec=0.01)
        
        if node.update_visual_localization():
            self.vision_applied = True

        if hasattr(node, "update_visual_localization"):
            now = time.time()
            if now - self.last_visual_update_time >= self.visual_update_period:
                node.update_visual_localization()
                self.last_visual_update_time = now

    def reset_smoothing(self):
        self.last_v_cmd = 0.0
        self.last_omega_cmd = 0.0

    def smooth_command(self, v, omega):
        """
        Limit per-loop change in v and omega to reduce jerky motion.
        """
        dv = clip(v - self.last_v_cmd, -self.max_v_step, self.max_v_step)
        domega = clip(
            omega - self.last_omega_cmd,
            -self.max_omega_step,
            self.max_omega_step,
        )

        self.last_v_cmd += dv
        self.last_omega_cmd += domega

        return self.last_v_cmd, self.last_omega_cmd

    def publish_velocity(self, v, omega):
        """
        Convert desired v, omega to wheel commands and publish.
        Also update dead reckoning using the clipped motor commands.
        """
        node = self.node
        kin = node.kinematics

        left_cmd, right_cmd = kin.to_wheels(v, omega)
        left_cmd, right_cmd = node.publish_motor(left_cmd, right_cmd)

        v_actual, omega_actual = kin.from_wheels(left_cmd, right_cmd)

        return v_actual, omega_actual, left_cmd, right_cmd

    # def turn_to_heading(self, target_heading):
    #     """
    #     HW1-style turn in place, but with HW2 feedback update.

    #     Behavior:
    #       - If AprilTag is visible, update_visual_localization() may correct node.pose.yaw.
    #       - If no AprilTag is visible, node.pose.yaw is still updated by IMU callback.
    #       - Motor command uses the known-good HW1 bang-bang turning command.
    #     """
    #     node = self.node
    #     target_heading = wrap_to_pi(target_heading)

    #     stable_start = None
    #     last_time = time.time()
    #     start_time = last_time

    #     node.get_logger().info(
    #         f'[HW2] HW1-style turning to heading {target_heading:.3f} rad'
    #     )

    #     while rclpy.ok():
    #         self.update_feedback()

    #         now = time.time()
    #         dt = now - last_time
    #         last_time = now

    #         current_yaw = node.pose.yaw
    #         current_rate = node.pose.yaw_rate
    #         moving = abs(current_rate) > self.stopped_rate

    #         error = wrap_to_pi(target_heading - current_yaw)

    #         # Where the robot would end up if command is cut now.
    #         lead = current_rate * self.coast_time if moving else 0.0
    #         predicted_yaw = wrap_to_pi(current_yaw + lead)
    #         pred_error = wrap_to_pi(target_heading - predicted_yaw)

    #         not_reached = abs(error) > self.yaw_tolerance
    #         not_predicted_reached = error * pred_error > 0.0

    #         if not_reached and not_predicted_reached:
    #             turn_cmd = math.copysign(node.kinematics.turn_cmd, error)
    #         else:
    #             turn_cmd = 0.0

    #         left_cmd, right_cmd = node.publish_motor(-turn_cmd, turn_cmd)

    #         node.get_logger().info(
    #             f'[HW2 TURN] target={target_heading:.3f}, '
    #             f'yaw={current_yaw:.3f}, err={error:.3f}, '
    #             f'pred={pred_error:.3f}, rate={current_rate:.3f}, '
    #             f'cmd={turn_cmd:.3f}, '
    #             f'L={left_cmd:.3f}, R={right_cmd:.3f}, '
    #             f'tags={getattr(node, "tags_seen", 0)}'
    #         )

    #         if not moving and abs(error) < self.yaw_tolerance:
    #             if stable_start is None:
    #                 stable_start = now
    #             elif now - stable_start >= self.settle_time:
    #                 break
    #         else:
    #             stable_start = None

    #         if now - start_time > self.turn_timeout:
    #             node.get_logger().warn(
    #                 f'[HW2] Turn timeout after {self.turn_timeout:.1f} s, '
    #                 f'err={error:.3f}, rate={current_rate:.3f}'
    #             )
    #             break

    #     node.stop_robot(self.pause_time)
    #     self.reset_smoothing()


    def turn_to_heading(self, target_heading):
        """
        HW1-style turn in place for HW2.

        This version intentionally does NOT use PID angular velocity.
        It uses the same bang-bang motor command as HW1:

            node.publish_motor(-turn_cmd, turn_cmd)

        Feedback behavior:
          - update_feedback() spins ROS callbacks, so IMU updates node.pose.yaw.
          - update_feedback() also tries AprilTag visual localization.
          - If AprilTag is visible, node.pose.yaw may be corrected by vision.
          - If no AprilTag is visible, node.pose.yaw comes from IMU integration.

        Therefore:
          - With AprilTag: turn uses AprilTag-corrected yaw.
          - Without AprilTag: turn behaves like HW1.
        """
        node = self.node
        target_heading = wrap_to_pi(target_heading)

        stable_start = None
        last_time = time.time()
        start_time = last_time

        node.get_logger().info(
            f'[HW2] HW1-style turning to heading {target_heading:.3f} rad'
        )

        while rclpy.ok():
            # This replaces HW1's:
            #     rclpy.spin_once(node, timeout_sec=0.01)
            #
            # It still spins IMU callbacks, but also updates AprilTag localization.
            self.update_feedback()

            now = time.time()
            dt = now - last_time
            last_time = now

            current_yaw = node.pose.yaw
            current_rate = node.pose.yaw_rate

            moving = abs(current_rate) > self.stopped_rate

            error = wrap_to_pi(target_heading - current_yaw)

            # Same prediction logic as HW1.
            # Estimate where the robot will coast to if command is cut now.
            if moving:
                lead = current_rate * self.coast_time
            else:
                lead = 0.0

            predicted_yaw = wrap_to_pi(current_yaw + lead)
            pred_error = wrap_to_pi(target_heading - predicted_yaw)

            not_reached = abs(error) > self.yaw_tolerance
            not_predicted_reached = error * pred_error > 0.0

            # This is the important HW1-style part:
            # directly command motor values, not omega -> to_wheels().
            if not_reached and not_predicted_reached:
                turn_cmd = math.copysign(node.kinematics.turn_cmd, error)
            else:
                turn_cmd = 0.0

            left_cmd, right_cmd = node.publish_motor(-turn_cmd, turn_cmd)

            node.get_logger().info(
                f'[HW2 TURN] target={target_heading:.3f}, '
                f'yaw={current_yaw:.3f}, '
                f'err={error:.3f}, '
                f'pred={pred_error:.3f}, '
                f'rate={current_rate:.3f}, '
                f'moving={moving}, '
                f'cmd={turn_cmd:.3f}, '
                f'L={left_cmd:.3f}, R={right_cmd:.3f}, '
                f'tags={getattr(node, "tags_seen", 0)}, '
                f'loop_dt={dt*1000:.0f}ms, '
                f'imu_age={(now - node.pose.last_wall)*1000:.0f}ms, '
                f'dropped={node.pose.dropped}'
            )

            # Same stopping condition as HW1.
            if not moving and abs(error) < self.yaw_tolerance:
                if stable_start is None:
                    stable_start = now
                elif now - stable_start >= self.settle_time:
                    break
            else:
                stable_start = None

            if now - start_time > self.turn_timeout:
                node.get_logger().warn(
                    f'[HW2] Turn timeout after {self.turn_timeout:.1f} s, '
                    f'err={error:.3f}, '
                    f'rate={current_rate:.3f}, '
                    f'target={target_heading:.3f}, '
                    f'yaw={current_yaw:.3f}'
                )
                break

        node.stop_robot(self.pause_time)
        self.reset_smoothing()

    def drive_to_pose(self, goal_x, goal_y, goal_theta):
        """
        Closed-loop pose controller.

        The controller computes rho, alpha, beta from the current fused pose
        to the target waypoint. Visual localization continuously corrects
        node.pose during this loop.
        """
        node = self.node
        # kin = node.kinematics

        self.reset_smoothing()

        start_time = time.time()
        last_time = start_time
        best_rho = float("inf")

        node.get_logger().info(
            f'[HW2] Driving to pose '
            f'({goal_x:.2f}, {goal_y:.2f}, {goal_theta:.2f})'
        )

        while rclpy.ok():
            self.update_feedback()

            now = time.time()
            dt = now - last_time
            last_time = now

            if dt <= 0.0:
                continue

            dx = goal_x - node.pose.x
            dy = goal_y - node.pose.y
            rho = math.hypot(dx, dy)

            if rho < self.rho_tolerance:
                node.get_logger().info(
                    f'[HW2] Reached position tolerance, rho={rho:.3f}'
                )
                break

            if now - start_time > self.pose_timeout:
                node.get_logger().warn(
                    f'[HW2] drive_to_pose timeout, rho={rho:.3f}'
                )
                break

            # If rho gets much worse, stop to avoid orbiting forever.
            if self.vision_applied:
                best_rho = rho
                self.vision_applied = False
            if rho > best_rho + 0.35:
                node.get_logger().warn(
                    f'[HW2] Giving up because rho increased: '
                    f'rho={rho:.3f}, best={best_rho:.3f}'
                )
                break

            best_rho = min(best_rho, rho)

            bearing = math.atan2(dy, dx)

            alpha = wrap_to_pi(bearing - node.pose.yaw)
            beta = wrap_to_pi(goal_theta - bearing)

            # If target is mostly behind the robot, first turn toward it.
            # This avoids driving large arcs and makes motion smoother.
            if abs(alpha) > math.pi * 0.75:
                node.get_logger().info(
                    f'[HW2] Target behind robot, pre-aligning. alpha={alpha:.3f}'
                )
                break

            # Linear velocity slows down near target.
            v_cmd = self.k_rho * rho
            v_cmd = clip(v_cmd, self.v_min, self.v_max)

            # Slow down if heading error is large.
            heading_scale = max(0.25, math.cos(alpha))
            v_cmd *= heading_scale

            # If heading error is very large, rotate more and translate less.
            if abs(alpha) > 0.9:
                v_cmd = min(v_cmd, 0.12)

            # omega_cmd = self.k_alpha * alpha + self.k_beta * beta
            # omega_cmd = clip(omega_cmd, -self.omega_max, self.omega_max)

            omega_cmd = self.k_alpha * alpha
            omega_cmd = clip(omega_cmd, -self.omega_max, self.omega_max)

            v_cmd, omega_cmd = self.smooth_command(v_cmd, omega_cmd)

            v_actual, omega_actual, left_cmd, right_cmd = self.publish_velocity(
                v_cmd,
                omega_cmd,
            )

            # Dead reckoning propagation.
            # Visual localization may correct this pose during update_feedback().
            node.pose.update_position(v_actual, dt)

            node.get_logger().info(
                f'[HW2 POSE] x={node.pose.x:.2f}, y={node.pose.y:.2f}, '
                f'yaw={node.pose.yaw:.2f}, rho={rho:.3f}, '
                f'alpha={alpha:.3f}, beta={beta:.3f}, '
                f'v={v_cmd:.3f}, w={omega_cmd:.3f}, '
                f'L={left_cmd:.3f}, R={right_cmd:.3f}, '
                f'tags={getattr(node, "tags_seen", 0)}'
            )

        node.stop_robot(self.pause_time)
        self.reset_smoothing()

    def drive_to_pose_final_turn(self, goal_x, goal_y, goal_theta):
        """
        Go to target x,y first, then rotate to target theta.
        """
        node = self.node

        self.update_feedback()

        dx = goal_x - node.pose.x
        dy = goal_y - node.pose.y

        if math.hypot(dx, dy) > self.rho_tolerance:
            bearing = math.atan2(dy, dx)
            heading_error = wrap_to_pi(bearing - node.pose.yaw)

            if abs(heading_error) > self.prealign_tolerance:
                self.turn_to_heading(bearing)

            self.drive_to_pose(goal_x, goal_y, goal_theta)

        self.turn_to_heading(goal_theta)

    def turn_straight_final_turn(self, goal_x, goal_y, goal_theta):
        """
        Optional HW1-style behavior, but with visual correction.
        This is useful for comparison, but drive_to_pose_final_turn is better for HW2.
        """
        node = self.node

        self.update_feedback()

        dx = goal_x - node.pose.x
        dy = goal_y - node.pose.y
        distance = math.hypot(dx, dy)
        heading = math.atan2(dy, dx)

        if distance > self.rho_tolerance:
            self.turn_to_heading(heading)
            self.drive_straight_with_heading_hold(distance, heading)

        self.turn_to_heading(goal_theta)

    def drive_straight_with_heading_hold(self, distance, target_heading):
        """
        Drive a distance while holding heading.
        This is mostly for comparison with HW1.
        """
        if distance <= 0.001:
            return

        node = self.node
        target_heading = wrap_to_pi(target_heading)

        speed = min(node.kinematics.forward_speed_mps, self.v_max)
        drive_time = distance / speed

        heading_pid = PID(
            kp=0.8,
            ki=0.02,
            kd=0.04,
            output_limit=0.35,
            integral_limit=1.0,
        )

        self.reset_smoothing()

        start_time = time.time()
        last_time = start_time

        node.get_logger().info(
            f'[HW2] Drive straight distance={distance:.3f}, '
            f'time={drive_time:.2f}, heading={target_heading:.3f}'
        )

        while rclpy.ok() and time.time() - start_time < drive_time:
            self.update_feedback()

            now = time.time()
            dt = now - last_time
            last_time = now

            if dt <= 0.0:
                continue

            yaw_error = wrap_to_pi(target_heading - node.pose.yaw)
            omega_cmd = heading_pid.update(yaw_error, dt)
            omega_cmd = clip(omega_cmd, -0.35, 0.35)

            v_cmd, omega_cmd = self.smooth_command(speed, omega_cmd)

            v_actual, omega_actual, left_cmd, right_cmd = self.publish_velocity(
                v_cmd,
                omega_cmd,
            )

            node.pose.update_position(v_actual, dt)

            remaining = drive_time - (now - start_time)

            node.get_logger().info(
                f'[HW2 STRAIGHT] yaw={node.pose.yaw:.3f}, '
                f'err={yaw_error:.3f}, v={v_cmd:.3f}, '
                f'w={omega_cmd:.3f}, L={left_cmd:.3f}, R={right_cmd:.3f}, '
                f'remaining={remaining:.2f}'
            )

        node.stop_robot(self.pause_time)
        self.reset_smoothing()