import math
import time

import rclpy

import waypoint_follower.core.config as cfg
from waypoint_follower.core.pid import PID
from waypoint_follower.core.utils import wrap_to_pi, clip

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

        # ----------------------------
        # Turn tuning
        # ----------------------------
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
        self.k_beta = -0.45

        # If visual pose is not available, the robot still uses dead reckoning.
        self.visual_update_period = 0.02
        self.last_visual_update_time = 0.0
        self.vision_applied = False

    def update_feedback(self):
        rclpy.spin_once(self.node, timeout_sec=0.01)
        if self.node.pose.fuse_tags(self.node.tag_localizer, self.node.get_logger()):
            self.vision_applied = True
        self.node.log_pose()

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
        Turn in place, no PID
        Prioritizes tag yaw if tag visible
        """
        node = self.node
        target_heading = wrap_to_pi(target_heading)

        stable_start = None
        last_time = time.time()
        start_time = last_time

        node.get_logger().info(
            f'turning to heading {target_heading:.3f} rad'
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

            moving = abs(current_rate) > cfg.STOPPED_RATE

            error = wrap_to_pi(target_heading - current_yaw)

            # Same prediction logic as HW1.
            # Estimate where the robot will coast to if command is cut now.
            if moving:
                lead = current_rate * cfg.COAST_TIME
            else:
                lead = 0.0

            predicted_yaw = wrap_to_pi(current_yaw + lead)
            pred_error = wrap_to_pi(target_heading - predicted_yaw)

            not_reached = abs(error) > cfg.YAW_TOLERANCE
            not_predicted_reached = error * pred_error > 0.0

            # This is the important HW1-style part:
            # directly command motor values, not omega -> to_wheels().
            if not_reached and not_predicted_reached:
                turn_cmd = math.copysign(node.kinematics.turn_cmd, error)
            else:
                turn_cmd = 0.0

            left_cmd, right_cmd = node.drive.publish_motor(-turn_cmd, turn_cmd)

            node.get_logger().info(
                f'[HW2 TURN] target={target_heading:.3f}, '
                f'yaw={current_yaw:.3f}, '
                f'err={error:.3f}, '
                f'pred={pred_error:.3f}, '
                f'rate={current_rate:.3f}, '
                f'moving={moving}, '
                f'cmd={turn_cmd:.3f}, '
                f'L={left_cmd:.3f}, R={right_cmd:.3f}, '
                # f'tags={getattr(node, "tags_seen", 0)}, '
                f'loop_dt={dt*1000:.0f}ms, '
                f'imu_age={(now - node.pose.last_wall)*1000:.0f}ms, '
                f'dropped={node.pose.dropped}'
            )

            # Same stopping condition as HW1.
            if not moving and abs(error) < cfg.YAW_TOLERANCE:
                if stable_start is None:
                    stable_start = now
                elif now - stable_start >= cfg.SETTLE_TIME:
                    break
            else:
                stable_start = None

            if now - start_time > cfg.TURN_TIMEOUT:
                node.get_logger().warn(
                    f'[HW2] Turn timeout after {cfg.TURN_TIMEOUT:.1f} s, '
                    f'err={error:.3f}, '
                    f'rate={current_rate:.3f}, '
                    f'target={target_heading:.3f}, '
                    f'yaw={current_yaw:.3f}'
                )
                break

        node.drive.stop_robot(cfg.PAUSE_TIME)
        node.drive.reset_smoothing()

    def drive_to_pose(self, goal_x, goal_y, goal_theta):
        """
        Closed-loop pose controller.

        The controller computes rho, alpha, beta from the current fused pose
        to the target waypoint. Visual localization continuously corrects
        node.pose during this loop.
        """
        node = self.node
        # kin = node.kinematics

        node.drive.reset_smoothing()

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

            if rho < cfg.RHO_TOLERANCE:
                node.get_logger().info(
                    f'[HW2] Reached position tolerance, rho={rho:.3f}'
                )
                break

            if now - start_time > cfg.POSE_TIMEOUT:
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
            v_cmd = cfg.K_RHO * rho
            v_cmd = clip(v_cmd, cfg.V_MIN, cfg.V_MAX)

            # Slow down if heading error is large.
            heading_scale = max(0.25, math.cos(alpha))
            v_cmd *= heading_scale

            # If heading error is very large, rotate more and translate less.
            if abs(alpha) > 0.9:
                v_cmd = min(v_cmd, 0.12)

            # fade beta out as the goal moves off to the side (full below 45°, zero above 75°)
            a0, a1 = math.radians(45), math.radians(75)
            beta_gate = min(1.0, max(0.0, (a1 - abs(alpha)) / (a1 - a0)))
            omega_cmd = cfg.K_ALPHA * alpha + cfg.K_BETA * beta_gate * beta

            # omega_cmd = cfg.K_ALPHA * alpha + cfg.K_BETA * beta
            # omega_cmd = clip(omega_cmd, -cfg.OMEGA_MAX, cfg.OMEGA_MAX)

            # omega_cmd = cfg.K_ALPHA * alpha
            # omega_cmd = clip(omega_cmd, -cfg.OMEGA_MAX, cfg.OMEGA_MAX)

            v_cmd, omega_cmd = node.drive.smooth_command(v_cmd, omega_cmd)

            v_actual, omega_actual, left_cmd, right_cmd = node.drive.publish_velocity(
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
                f'L={left_cmd:.3f}, R={right_cmd:.3f}'
            )

        node.drive.stop_robot(cfg.PAUSE_TIME)
        node.drive.reset_smoothing()

    def drive_to_pose_final_turn(self, goal_x, goal_y, goal_theta):
        """
        Go to target x,y first, then rotate to target theta.
        """
        node = self.node

        self.update_feedback()

        dx = goal_x - node.pose.x
        dy = goal_y - node.pose.y

        if math.hypot(dx, dy) > cfg.RHO_TOLERANCE:
            bearing = math.atan2(dy, dx)
            heading_error = wrap_to_pi(bearing - node.pose.yaw)

            if abs(heading_error) > cfg.PREALIGN_TOLERANCE:
                self.turn_to_heading(bearing)

            self.drive_to_pose(goal_x, goal_y, goal_theta)

        self.turn_to_heading(goal_theta)



# ---------------------------------------------------------------------------------------------------
# OLD
# ---------------------------------------------------------------------------------------------------

    def turn_straight_final_turn(self, goal_x, goal_y, goal_theta):
        node = self.node

        self.update_feedback()

        dx = goal_x - node.pose.x
        dy = goal_y - node.pose.y
        distance = math.hypot(dx, dy)
        heading = math.atan2(dy, dx)

        for _ in range(cfg.MAX_CONTROL_LOOPS):
            self.turn_to_heading(heading)

            self.drive_straight_with_heading_hold(distance, heading)

            if distance <= cfg.RHO_TOLERANCE:
                break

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

        speed = min(node.kinematics.forward_speed_mps, cfg.V_MAX)
        drive_time = distance / speed

        heading_pid = PID(
            kp=0.8,
            ki=0.02,
            kd=0.04,
            output_limit=0.35,
            integral_limit=1.0,
        )

        node.drive.reset_smoothing()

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

            v_cmd, omega_cmd = node.drive.smooth_command(speed, omega_cmd)

            v_actual, omega_actual, left_cmd, right_cmd = node.drive.publish_velocity(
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

        node.drive.stop_robot(cfg.PAUSE_TIME)
        node.drive.reset_smoothing()

class TrajectoriesHW3(TrajectoriesHW2):
    """
    Drives toward the waypoint in short hops and stops after each one so the camera
    gets clean tag detections
      - while driving a hop: gyro + dead reckoning only, no tag updates
      - while stopped: tag updates (EKF-SLAM observe / add landmark)
    """

    def drive_to_pose(self, goal_x, goal_y, goal_theta):
        if not cfg.STOP_AND_GO:
            # continuous HW2 drive: tags used while moving, beta steering, POSE_TIMEOUT
            return super().drive_to_pose(goal_x, goal_y, goal_theta)

        node = self.node

        start_rho = math.hypot(goal_x - node.pose.x, goal_y - node.pose.y)
        max_hops = int(2 * start_rho / cfg.HOP_DIST) + 5

        node.get_logger().info(
            f'[HW3] Stop-and-go to ({goal_x:.2f}, {goal_y:.2f}), '
            f'rho={start_rho:.3f}, max hops={max_hops}'
        )

        rho = None
        for _ in range(max_hops):
            self.update_feedback()

            dx = goal_x - node.pose.x
            dy = goal_y - node.pose.y
            rho = math.hypot(dx, dy)
            bearing = math.atan2(dy, dx)
            alpha = wrap_to_pi(bearing - node.pose.yaw)

            if rho < cfg.RHO_TOLERANCE:
                node.get_logger().info(f'[HW3] Reached position tolerance, rho={rho:.3f}')
                return

            # goal is behind and close: a tag fix moved us past it, turning around is not worth it
            if abs(alpha) > math.pi / 2 and rho < 0.01:
                node.get_logger().info(f'[HW3] Passed the goal, rho={rho:.3f}')
                return

            if abs(alpha) > cfg.PREALIGN_TOLERANCE:
                self.turn_to_heading(bearing)

            self.drive_hop(goal_x, goal_y, min(cfg.HOP_DIST, rho))
            self.stop_and_look()

            # tags keep disagreeing with the pose by a lot: stop and look around to re-localize;
            # the next loop recomputes rho / alpha from the corrected pose
            if node.pose.lost:
                node.get_logger().warn('[HW3] Lost (tags keep rejecting): looking around to re-localize')
                self.look_around(cfg.SCAN_STEP_DEG)
                node.pose.rejected_in_a_row = 0

        node.get_logger().warn(f'[HW3] Hop limit reached, rho={rho:.3f}')

    def drive_hop(self, goal_x, goal_y, distance):
        """Drive `distance` m (by dead reckoning) toward the goal, steering on the gyro heading."""
        node = self.node
        node.drive.reset_smoothing()

        driven = 0.0
        start_time = time.time()
        last_time = start_time

        # tags are fused while driving too, but trusted less (blur, latency);
        # their rejections don't count toward being lost
        node.pose.estimator.noise_scale = cfg.MOVING_TAG_NOISE_SCALE
        node.pose.moving = True
        try:
            while rclpy.ok() and driven < distance and time.time() - start_time < 5.0:
                self.update_feedback()  # tags fused while moving, with inflated noise

                now = time.time()
                dt = now - last_time
                last_time = now

                if dt <= 0.0:
                    continue

                dx = goal_x - node.pose.x
                dy = goal_y - node.pose.y
                rho = math.hypot(dx, dy)
                alpha = wrap_to_pi(math.atan2(dy, dx) - node.pose.yaw)

                v_cmd = clip(cfg.K_RHO * rho, cfg.V_MIN, cfg.V_MAX)
                omega_cmd = clip(cfg.K_ALPHA * alpha, -cfg.OMEGA_MAX, cfg.OMEGA_MAX)

                v_cmd, omega_cmd = node.drive.smooth_command(v_cmd, omega_cmd)
                v_actual, omega_actual, left_cmd, right_cmd = node.drive.publish_velocity(v_cmd, omega_cmd)

                node.pose.update_position(v_actual, dt)
                driven += abs(v_actual) * dt

                node.log_pose()
                node.get_logger().info(
                    f'[HW3 HOP] x={node.pose.x:.2f}, y={node.pose.y:.2f}, '
                    f'yaw={node.pose.yaw:.2f}, rho={rho:.3f}, alpha={alpha:.3f}, '
                    f'driven={driven:.3f}/{distance:.3f}, '
                    f'v={v_cmd:.3f}, w={omega_cmd:.3f}, L={left_cmd:.3f}, R={right_cmd:.3f}'
                )
        finally:
            node.pose.estimator.noise_scale = 1.0
            node.pose.moving = False

    def stop_and_look(self):
        """Stop, wait for detections from the moving part to age out, then use tags."""
        node = self.node
        node.drive.stop_robot(max(cfg.STOP_SETTLE, cfg.MAX_TAG_AGE))

        end = time.time() + cfg.STOP_LOOK
        while rclpy.ok() and time.time() < end:
            self.update_feedback()

        node.drive.reset_smoothing()

    def look_around(self, step_deg=45.0):
        """
        Turn a full circle in place in steps, stopping after each step to take clean tag fixes.
        Tags are not used while turning (turn-rate gate in fuse_tags; they are blurred and late anyway).
        Ends facing the heading it started at.
        """
        node = self.node
        start_yaw = node.pose.yaw
        steps = int(round(360.0 / step_deg))

        node.get_logger().info(f'Looking around: {steps} steps of {step_deg:.0f} deg')

        self.stop_and_look()                    # what is in front first
        for k in range(1, steps + 1):
            self.turn_to_heading(start_yaw + math.radians(step_deg * k))
            self.stop_and_look()