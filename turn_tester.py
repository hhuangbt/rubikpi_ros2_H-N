import math
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Float32MultiArray

LEFT_SCALE = 1.0
RIGHT_SCALE = 1.0
MIN_TURN_V = 0.5   # EDIT THIS: in-place turn command (equal-effective wheel speed)

def wrap_to_pi(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quaternion(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class MotorCommandTester(Node):
    def __init__(self):
        super().__init__('motor_command_tester')
        self.pub = self.create_publisher(Float32MultiArray, 'motor_commands', 10)
        self.create_subscription(Imu, 'imu_data', self.imu_cb, 10)
        self.yaw = None

    def imu_cb(self, msg):
        self.yaw = yaw_from_quaternion(msg.orientation)

    def send(self, left, right):
        """left/right are equal-effective wheel speeds; scales applied here."""
        msg = Float32MultiArray()
        msg.data = [float(left * LEFT_SCALE), float(right * RIGHT_SCALE)]
        self.pub.publish(msg)

    def spin_for(self, left, right, duration, rate_hz=20):
        """Publish at rate_hz while servicing IMU callbacks."""
        period = 1.0 / rate_hz
        end = time.time() + duration
        while rclpy.ok() and time.time() < end:
            self.send(left, right)
            t_next = time.time() + period
            while time.time() < t_next:
                rclpy.spin_once(self, timeout_sec=max(0.0, t_next - time.time()))

    def stop(self, duration=1.0):
        # keeps publishing zeros (and reading IMU) so we can watch the coast
        self.spin_for(0.0, 0.0, duration)

    def turn_test(self, cmd, duration):
        """Spin left at `cmd` for `duration` s; report angle and rate."""
        while rclpy.ok() and self.yaw is None:
            rclpy.spin_once(self, timeout_sec=0.1)

        start = self.yaw
        self.spin_for(-cmd, cmd, duration)
        at_stop = self.yaw
        self.stop(1.0)                       # let it coast to rest
        final = self.yaw

        turned = math.degrees(wrap_to_pi(at_stop - start)) # pyright: ignore[reportOperatorIssue]
        total = math.degrees(wrap_to_pi(final - start)) # pyright: ignore[reportOperatorIssue]
        self.get_logger().info(
            f'cmd={cmd:.2f}  dur={duration:.1f}s  '
            f'at_stop={turned:.1f} deg  after_coast={total:.1f} deg  '
            f'rate={turned / duration:.1f} deg/s  '
            f'coast_overshoot={total - turned:.1f} deg'
        )

    def wait_for_imu(self):
        t = time.time()
        while rclpy.ok() and self.yaw is None:
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.time() - t > 2.0:
                self.get_logger().warn('No /imu_data yet. Is motor_controller_node running?')
                t = time.time()

    def turn_90_test(self, cmd=None, target_deg=90.0, timeout=10.0):
        cmd = MIN_TURN_V if cmd is None else cmd
        self.wait_for_imu()
        start = self.yaw
        target = math.radians(target_deg)
        self.get_logger().info(
            f'Turning left {target_deg:.0f} deg at cmd={cmd:.2f} '
            f'(motor L={-cmd * LEFT_SCALE:.3f}, R={cmd * RIGHT_SCALE:.3f})'
        )

        t0 = time.time()
        while rclpy.ok() and time.time() - t0 < timeout:
            if wrap_to_pi(self.yaw - start) >= target: # type: ignore
                break
            self.spin_for(-cmd, cmd, 0.05)

        at_trigger = math.degrees(wrap_to_pi(self.yaw - start)) # type: ignore
        self.stop(1.5)
        final = math.degrees(wrap_to_pi(self.yaw - start)) # type: ignore

        if at_trigger < 5.0:
            self.get_logger().warn(
                f'Robot barely moved ({at_trigger:.1f} deg). MIN_TURN_V={cmd:.2f} is below the deadband; raise it.'
            )
        self.get_logger().info(
            f'at_trigger={at_trigger:.1f} deg  final={final:.1f} deg  '
            f'overshoot={final - target_deg:+.1f} deg'
        )

    def run_test(self):
        time.sleep(1.0)
        self.turn_90_test()

def main(args=None):
    rclpy.init(args=args)
    node = MotorCommandTester()
    try:
        node.run_test()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop(0.5)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()