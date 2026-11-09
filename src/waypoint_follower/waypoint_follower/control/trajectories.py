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







class TrajectoriesHW3:
    """
    Closed-loop waypoint controller for HW3 SLAM.

    Compared with HW2:
      - This controller is intended for EKF-SLAM style updates.
      - It continuously calls node.pose.fuse_tags(...) so detected tags
        can be used as landmark observations.
      - Motion is intentionally slower and smoother to improve landmark
        detection and reduce process noise.
      - The robot pose is propagated using dead reckoning / commanded velocity.
      - Landmark updates are handled by node.pose.fuse_tags(...).

    Expected node fields:
      node.pose
      node.drive
      node.kinematics
      node.tag_localizer
      node.log_pose()
      node.get_logger()
    """

    def __init__(self, node):
        self.node = node

        # ----------------------------
        # SLAM-friendly speed limits
        # ----------------------------
        # These are intentionally conservative.
        # You can tune them depending on your robot.
        self.v_max = min(cfg.V_MAX, 0.12)
        self.v_min = min(cfg.V_MIN, 0.04)
        self.omega_max = min(cfg.OMEGA_MAX, 0.45)

        # Keep turns slow so tags remain visible and motion noise is smaller.
        self.turn_cmd = min(node.kinematics.turn_cmd, 0.28)

        # Controller gains for pose tracking.
        # Lower gains than HW2 usually give smoother SLAM data.
        self.k_rho = min(cfg.K_RHO, 0.45)
        self.k_alpha = min(cfg.K_ALPHA, 1.2)
        self.k_beta = -0.25

        # HW3 tolerances.
        # You can loosen these if robot keeps oscillating near waypoints.
        self.rho_tolerance = max(cfg.RHO_TOLERANCE, 0.08)
        self.yaw_tolerance = max(cfg.YAW_TOLERANCE, 0.08)
        self.prealign_tolerance = max(cfg.PREALIGN_TOLERANCE, 0.15)

        # Timeouts.
        self.turn_timeout = cfg.TURN_TIMEOUT
        self.pose_timeout = cfg.POSE_TIMEOUT

        # Feedback bookkeeping.
        self.vision_applied = False
        self.last_feedback_time = 0.0

    def update_feedback(self):
        """
        Process ROS callbacks, update IMU, update EKF-SLAM with tag observations,
        and log the current estimated pose.

        For HW3, pose.fuse_tags(...) should be interpreted as the landmark
        measurement update step. If your Pose class calls an EKF-SLAM estimator
        internally, this is where the map gets updated.
        """
        rclpy.spin_once(self.node, timeout_sec=0.01)

        try:
            updated = self.node.pose.fuse_tags(
                self.node.tag_localizer,
                self.node.get_logger()
            )
            if updated:
                self.vision_applied = True
        except AttributeError:
            self.node.get_logger().warn(
                '[HW3] pose.fuse_tags(...) or tag_localizer not available.'
            )

        self.node.log_pose()

    def turn_to_heading(self, target_heading):
        """
        Slow in-place turn to target heading.

        This is similar to HW2 but uses smaller turn commands.
        During the turn, tag observations are still processed by the SLAM update.
        """
        node = self.node
        target_heading = wrap_to_pi(target_heading)

        stable_start = None
        start_time = time.time()
        last_time = start_time

        node.drive.reset_smoothing()

        node.get_logger().info(
            f'[HW3] Turning to heading {target_heading:.3f} rad'
        )

        while rclpy.ok():
            self.update_feedback()

            now = time.time()
            dt = now - last_time
            last_time = now

            current_yaw = node.pose.yaw
            current_rate = node.pose.yaw_rate
            error = wrap_to_pi(target_heading - current_yaw)

            moving = abs(current_rate) > cfg.STOPPED_RATE

            if moving:
                lead = current_rate * cfg.COAST_TIME
            else:
                lead = 0.0

            predicted_yaw = wrap_to_pi(current_yaw + lead)
            pred_error = wrap_to_pi(target_heading - predicted_yaw)

            not_reached = abs(error) > self.yaw_tolerance
            not_predicted_reached = error * pred_error > 0.0

            if not_reached and not_predicted_reached:
                turn_cmd = math.copysign(self.turn_cmd, error)
            else:
                turn_cmd = 0.0

            left_cmd, right_cmd = node.drive.publish_motor(-turn_cmd, turn_cmd)

            node.get_logger().info(
                f'[HW3 TURN] '
                f'target={target_heading:.3f}, '
                f'yaw={current_yaw:.3f}, '
                f'err={error:.3f}, '
                f'pred_err={pred_error:.3f}, '
                f'rate={current_rate:.3f}, '
                f'cmd={turn_cmd:.3f}, '
                f'L={left_cmd:.3f}, R={right_cmd:.3f}, '
                f'dt={dt*1000:.0f}ms'
            )

            if not moving and abs(error) < self.yaw_tolerance:
                if stable_start is None:
                    stable_start = now
                elif now - stable_start >= cfg.SETTLE_TIME:
                    break
            else:
                stable_start = None

            if now - start_time > self.turn_timeout:
                node.get_logger().warn(
                    f'[HW3] Turn timeout after {self.turn_timeout:.1f}s, '
                    f'err={error:.3f}, yaw={current_yaw:.3f}, '
                    f'target={target_heading:.3f}'
                )
                break

        node.drive.stop_robot(cfg.PAUSE_TIME)
        node.drive.reset_smoothing()

    def drive_to_pose_slam(self, goal_x, goal_y, goal_theta):
        """
        Drive toward a waypoint while continuously updating EKF-SLAM.

        The robot follows the estimated pose in node.pose.
        At every loop:
          1. Spin ROS callbacks.
          2. Fuse visible landmarks into the SLAM estimator.
          3. Compute control from estimated pose to target.
          4. Publish velocity command.
          5. Propagate robot pose by dead reckoning.

        This is suitable for HW3 square and octagon trajectories.
        """
        node = self.node

        node.drive.reset_smoothing()

        start_time = time.time()
        last_time = start_time
        best_rho = float("inf")

        node.get_logger().info(
            f'[HW3] Driving with SLAM to pose '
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
                    f'[HW3] Reached waypoint position, rho={rho:.3f}'
                )
                break

            if now - start_time > self.pose_timeout:
                node.get_logger().warn(
                    f'[HW3] drive_to_pose_slam timeout, rho={rho:.3f}'
                )
                break

            # Avoid orbiting forever.
            # If SLAM update happened, accept the new pose estimate and reset best rho.
            if self.vision_applied:
                best_rho = rho
                self.vision_applied = False

            if rho > best_rho + 0.45:
                node.get_logger().warn(
                    f'[HW3] Giving up because rho increased too much: '
                    f'rho={rho:.3f}, best={best_rho:.3f}'
                )
                break

            best_rho = min(best_rho, rho)

            bearing = math.atan2(dy, dx)
            alpha = wrap_to_pi(bearing - node.pose.yaw)
            beta = wrap_to_pi(goal_theta - bearing)

            # If target is too far behind, stop and let caller pre-align.
            if abs(alpha) > math.pi * 0.75:
                node.get_logger().info(
                    f'[HW3] Target behind robot, need pre-align. alpha={alpha:.3f}'
                )
                break

            # Translation command.
            v_cmd = self.k_rho * rho
            v_cmd = clip(v_cmd, self.v_min, self.v_max)

            # Slow down when heading error is large.
            heading_scale = max(0.20, math.cos(alpha))
            v_cmd *= heading_scale

            if abs(alpha) > 0.8:
                v_cmd = min(v_cmd, 0.07)

            # Rotation command.
            # Gate beta so final orientation does not dominate while far off line.
            a0 = math.radians(40)
            a1 = math.radians(80)
            beta_gate = min(1.0, max(0.0, (a1 - abs(alpha)) / (a1 - a0)))

            omega_cmd = self.k_alpha * alpha + self.k_beta * beta_gate * beta
            omega_cmd = clip(omega_cmd, -self.omega_max, self.omega_max)

            # Smooth velocity command.
            v_cmd, omega_cmd = node.drive.smooth_command(v_cmd, omega_cmd)

            v_actual, omega_actual, left_cmd, right_cmd = node.drive.publish_velocity(
                v_cmd,
                omega_cmd,
            )

            # Prediction step for robot pose.
            #
            # If your HW3 Pose / estimator has a real EKF predict step, you may
            # replace this with something like:
            #
            #     node.pose.predict(v_actual, omega_actual, dt)
            #
            # For compatibility with your HW2 code, we keep update_position().
            node.pose.update_position(v_actual, dt)

            node.get_logger().info(
                f'[HW3 POSE] '
                f'x={node.pose.x:.2f}, y={node.pose.y:.2f}, '
                f'yaw={node.pose.yaw:.2f}, '
                f'rho={rho:.3f}, alpha={alpha:.3f}, beta={beta:.3f}, '
                f'v={v_cmd:.3f}, w={omega_cmd:.3f}, '
                f'L={left_cmd:.3f}, R={right_cmd:.3f}'
            )

        node.drive.stop_robot(cfg.PAUSE_TIME)
        node.drive.reset_smoothing()

    def drive_to_pose_final_turn(self, goal_x, goal_y, goal_theta):
        """
        Main HW3 waypoint routine.

        Move to target x,y first, then rotate to target theta.
        Landmark observations are processed during both translation and turn.
        """
        node = self.node

        self.update_feedback()

        dx = goal_x - node.pose.x
        dy = goal_y - node.pose.y
        distance = math.hypot(dx, dy)

        if distance > self.rho_tolerance:
            bearing = math.atan2(dy, dx)
            heading_error = wrap_to_pi(bearing - node.pose.yaw)

            if abs(heading_error) > self.prealign_tolerance:
                self.turn_to_heading(bearing)

            self.drive_to_pose_slam(goal_x, goal_y, goal_theta)

        self.turn_to_heading(goal_theta)

    def drive_straight_with_heading_hold_slam(self, distance, target_heading):
        """
        Optional helper: drive a fixed distance while holding heading.

        This can be useful if you want square / octagon sides to be driven as
        straight line segments using heading hold instead of pose-to-pose
        feedback.

        Not required if you use drive_to_pose_final_turn().
        """
        if distance <= 0.001:
            return

        node = self.node
        target_heading = wrap_to_pi(target_heading)

        speed = self.v_max
        drive_time = distance / max(speed, 1e-6)

        heading_pid = PID(
            kp=0.65,
            ki=0.0,
            kd=0.03,
            output_limit=self.omega_max,
            integral_limit=0.5,
        )

        node.drive.reset_smoothing()

        start_time = time.time()
        last_time = start_time

        node.get_logger().info(
            f'[HW3] Drive straight with SLAM: '
            f'distance={distance:.3f}, '
            f'time={drive_time:.2f}, '
            f'heading={target_heading:.3f}'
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
            omega_cmd = clip(omega_cmd, -self.omega_max, self.omega_max)

            v_cmd, omega_cmd = node.drive.smooth_command(speed, omega_cmd)

            v_actual, omega_actual, left_cmd, right_cmd = node.drive.publish_velocity(
                v_cmd,
                omega_cmd,
            )

            node.pose.update_position(v_actual, dt)

            remaining = drive_time - (now - start_time)

            node.get_logger().info(
                f'[HW3 STRAIGHT] '
                f'yaw={node.pose.yaw:.3f}, '
                f'err={yaw_error:.3f}, '
                f'v={v_cmd:.3f}, '
                f'w={omega_cmd:.3f}, '
                f'L={left_cmd:.3f}, R={right_cmd:.3f}, '
                f'remaining={remaining:.2f}'
            )

        node.drive.stop_robot(cfg.PAUSE_TIME)
        node.drive.reset_smoothing()