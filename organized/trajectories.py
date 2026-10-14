from utils import wrap_to_pi

class Trajectory:
    def __init__(self):
        pass

    def turn_to_heading(self, target_heading):
            """
            Turn in place to target_heading using IMU yaw PID.
            target_heading is relative to initial robot heading.
            Unit: radians.
            """
            target_heading = wrap_to_pi(target_heading)

            # self.turn_pid.reset()

            self.get_logger().info(
                f'Turning to heading {target_heading:.3f} rad'
            )

            stable_start = None
            braking = False
            # last_time = time.time()

            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.01)
                now = time.time()

                # pid not particularly necessary needed since turning band is so tiny
                # dt = now - last_time
                # last_time = now

                current_yaw = self.yaw
                current_rate = self.yaw_rate
                moving = abs(current_rate) > self.stopped_rate

                abs_error = wrap_to_pi(target_heading - current_yaw)

                if braking:
                    # committed to stopping: hold zero until the robot has actually stopped
                    turn_cmd = 0.0
                    if not moving:
                        braking = False
                else:
                    predicted_yaw = wrap_to_pi(current_yaw + current_rate * self.coast_time)
                    pred_error = wrap_to_pi(target_heading - predicted_yaw)
                    if abs(pred_error) > self.yaw_tolerance:
                        turn_cmd = math.copysign(self.turn_cmd, pred_error)  # left if error > 0, right if < 0
                    else:
                        turn_cmd = 0.0
                        braking = True

                self.publish_motor(-turn_cmd, turn_cmd)

                self.get_logger().info(
                    f'TURN target={target_heading:.3f}, '
                    f'yaw={current_yaw:.3f}, '
                    f'error={abs_error:.3f}, '
                    f'cmd={turn_cmd:.3f}, '
                    f'L={-turn_cmd:.3f}, R={turn_cmd:.3f}'
                )

                # settle if tolerance within range, and not moving
                if not moving and abs(abs_error) < self.yaw_tolerance:
                    if stable_start is None:
                        stable_start = now
                    elif now - stable_start >= self.settle_time:
                        break
                else:
                    stable_start = None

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

            while rclpy.ok() and time.time() - start_time < drive_time:
                rclpy.spin_once(self, timeout_sec=0.01)

                now = time.time()
                dt = now - last_time
                last_time = now

                current_yaw = self.yaw
                abs_error = wrap_to_pi(target_heading - current_yaw)

                correction = self.drive_heading_pid.update(abs_error, dt)

                # Forward command uses your measured asymmetry:
                # left:right = 1:0.5
                # left_forward = self.base_forward_cmd * self.left_forward_scale
                # right_forward = self.base_forward_cmd * self.right_forward_scale

                # Positive correction should turn robot left:
                #   left decreases, right increases.
                left_cmd = self.base_forward_cmd - correction
                right_cmd = self.base_forward_cmd + correction

                self.publish_wheels(left_cmd, right_cmd)

                remaining = drive_time - (now - start_time)

                self.get_logger().info(
                    f'DRIVE yaw={current_yaw:.3f}, '
                    f'error={abs_error:.3f}, '
                    f'corr={correction:.3f}, '
                    f'L={left_cmd:.3f}, R={right_cmd:.3f}, '
                    f't_remaining={remaining:.2f}'
                )

            self.stop_robot(self.pause_time)

        def turn_straight_final_turn(self, segment_heading, segment_distance, final_heading):
            # 1. Turn to the direction of the segment.
            self.turn_to_heading(segment_heading)

            # 2. Drive straight while holding segment heading.
            self.drive_straight_with_heading_hold(
                segment_distance,
                segment_heading
            )

            # 3. At the waypoint, turn to the desired final waypoint heading.
            # in case that final state desired is not facing next waypoint.
            self.turn_to_heading(final_heading)

        def quintic(self, segment_heading, segment_distance, final_heading):
            pass

class IMUWaypointFollower(Node, TrajectoryMixin):
     