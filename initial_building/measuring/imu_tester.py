#!/usr/bin/env python3
"""
IMU tester for the RubikPi robot.

Spins the robot left in place at a fixed command and compares two yaw
estimates against each other (and against what you measure on the floor):

  * firmware yaw : the 'y' value the ESP32 reports, via the quaternion
  * gyro yaw     : angular_velocity.z (deg/s) integrated over time,
                   with the stationary bias subtracted

It also reports:
  * the IMU message rate and how many messages carry a NEW yaw value
  * the turn rate just before the stop command, the angle covered after it,
    and a suggested coast_time = coast_angle / rate
  * how long after the stop command the gyro still reported motion
    (if this is much longer than the robot visibly takes to stop, the extra
    time is data delay, not motion)

Requires motor_controller_node to be running (it owns the serial port and
publishes /imu_data).

Usage:
    python3 imu_tester.py                         # 90 deg at cmd 0.5
    python3 imu_tester.py --cmd 0.42
    python3 imu_tester.py --cal-seconds 60 --cal-only   # measure gyro bias only
    python3 imu_tester.py --no-prompt
"""

import argparse
import math
import statistics
import sys
import threading
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Imu
from std_msgs.msg import Float32MultiArray

PUBLISH_HZ = 20.0          # must stay well above the motor node's 0.15 s timeout
CALIBRATION_SECONDS = 1.5  # default; override with --cal-seconds
COAST_SECONDS = 1.5
LOG_PERIOD = 0.25
RATE_WINDOW = 0.5          # seconds before the stop used to measure turn rate
MOVING_THRESHOLD = 20.0    # deg/s; gyro above this counts as "still rotating"


def wrap_to_pi(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class ImuTester(Node):
    def __init__(self):
        super().__init__('imu_tester')

        self.motor_pub = self.create_publisher(Float32MultiArray, 'motor_commands', 10)
        # Depth 50 so a burst of messages is not dropped while we count them.
        self.create_subscription(Imu, 'imu_data', self.imu_cb, 50)

        self.lock = threading.Lock()

        # Running state, all updated in imu_cb under the lock.
        self.have_imu = False
        self.n_msgs = 0
        self.n_distinct = 0
        self.last_fw_yaw = None      # rad, last firmware yaw (wrapped)
        self.fw_total = 0.0          # deg, firmware yaw change, unwrapped
        self.gyro_total = 0.0        # deg, integrated gyro, bias-corrected
        self.gz = 0.0                # deg/s, latest raw gyro z
        self.last_gz = 0.0
        self.last_t = None
        self.gz_bias = 0.0           # deg/s
        self.cal_samples = []
        self.calibrating = False

    # ------------------------------------------------------------------ IMU
    def imu_cb(self, msg):
        fw_yaw = yaw_from_quaternion(msg.orientation)
        gz = msg.angular_velocity.z   # deg/s (firmware units)
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        with self.lock:
            self.have_imu = True
            self.n_msgs += 1

            if self.last_fw_yaw is not None:
                if fw_yaw != self.last_fw_yaw:
                    self.n_distinct += 1
                # Accumulate the wrapped difference so totals survive +/-180.
                self.fw_total += math.degrees(wrap_to_pi(fw_yaw - self.last_fw_yaw))
            self.last_fw_yaw = fw_yaw

            if self.last_t is not None:
                dt = t - self.last_t
                if 0.0 < dt < 0.2:    # ignore stalls and clock oddities
                    rate = 0.5 * (gz + self.last_gz) - self.gz_bias   # trapezoid
                    self.gyro_total += rate * dt
            self.last_t = t
            self.last_gz = gz
            self.gz = gz

            if self.calibrating:
                self.cal_samples.append(gz)

    def snapshot(self):
        with self.lock:
            return {
                'fw': self.fw_total,
                'gyro': self.gyro_total,
                'gz': self.gz,
                'msgs': self.n_msgs,
                'distinct': self.n_distinct,
            }

    def reset_totals(self):
        with self.lock:
            self.fw_total = 0.0
            self.gyro_total = 0.0
            self.n_msgs = 0
            self.n_distinct = 0

    # ---------------------------------------------------------------- motors
    def send(self, left, right):
        msg = Float32MultiArray()
        msg.data = [float(left), float(right)]
        self.motor_pub.publish(msg)

    def hold(self, left, right, seconds):
        """Publish a constant command at PUBLISH_HZ for `seconds`."""
        period = 1.0 / PUBLISH_HZ
        end = time.time() + seconds
        while rclpy.ok() and time.time() < end:
            self.send(left, right)
            time.sleep(period)

    def stop(self, seconds=0.5):
        self.hold(0.0, 0.0, seconds)

    # ----------------------------------------------------------------- phases
    def wait_for_imu(self, timeout=10.0):
        self.get_logger().info('Waiting for /imu_data ...')
        start = time.time()
        while rclpy.ok():
            with self.lock:
                if self.have_imu:
                    break
            if time.time() - start > timeout:
                self.get_logger().error(
                    'No /imu_data after %.0f s. Is motor_controller_node running?' % timeout)
                return False
            time.sleep(0.05)
        self.get_logger().info('IMU data received.')
        return True

    def calibrate(self, seconds):
        """Hold still, measure gyro bias and firmware yaw drift."""
        self.get_logger().info(
            f'Calibrating gyro bias for {seconds:.1f} s. Keep the robot still.')
        with self.lock:
            self.cal_samples = []
            self.calibrating = True
        fw_before = self.snapshot()['fw']

        self.stop(seconds)   # keeps the motor node's watchdog happy

        with self.lock:
            self.calibrating = False
            samples = list(self.cal_samples)
        fw_drift = self.snapshot()['fw'] - fw_before

        if len(samples) < 10:
            self.get_logger().error('Too few IMU samples during calibration.')
            return False

        mean = statistics.fmean(samples)
        median = statistics.median(samples)   # less sensitive to bumps than the mean
        noise = statistics.pstdev(samples)
        with self.lock:
            self.gz_bias = median
        self.get_logger().info(
            f'Gyro bias: median={median:.3f}, mean={mean:.3f} deg/s '
            f'(noise {noise:.3f} deg/s, {len(samples)} samples). Using the median. '
            f'Firmware yaw drift while still = {fw_drift:+.2f} deg.')
        return True

    def spin_test(self, cmd, target_deg, timeout):
        self.reset_totals()
        self.get_logger().info(
            f'Spinning left at cmd={cmd:.2f} (L={-cmd:.2f}, R={cmd:.2f}) '
            f'until gyro yaw reaches {target_deg:.0f} deg (timeout {timeout:.0f} s).')

        period = 1.0 / PUBLISH_HZ
        t0 = last_log = time.time()
        triggered = False
        history = []                      # (time, gyro angle) for the rate estimate

        while rclpy.ok() and time.time() - t0 < timeout:
            s = self.snapshot()
            history.append((time.time(), s['gyro']))
            if s['gyro'] >= target_deg:
                triggered = True
                break
            self.send(-cmd, cmd)
            now = time.time()
            if now - last_log >= LOG_PERIOD:
                last_log = now
                self.get_logger().info(
                    f't={now - t0:5.2f}s  gyro={s["gyro"]:7.1f} deg  '
                    f'firmware={s["fw"]:7.1f} deg  gz={s["gz"]:6.1f} deg/s')
            time.sleep(period)

        spin_elapsed = time.time() - t0
        at_stop = self.snapshot()

        # Turn rate over the last RATE_WINDOW seconds before the stop command.
        rate = 0.0
        recent = [(t, g) for t, g in history if t >= history[-1][0] - RATE_WINDOW] \
            if history else []
        if len(recent) >= 2 and recent[-1][0] > recent[0][0]:
            rate = (recent[-1][1] - recent[0][1]) / (recent[-1][0] - recent[0][0])

        # Command zero and keep reading, noting when the gyro last reports motion.
        t_stop = time.time()
        last_moving = 0.0
        while rclpy.ok() and time.time() - t_stop < COAST_SECONDS:
            self.send(0.0, 0.0)
            if abs(self.snapshot()['gz'] - self.gz_bias) > MOVING_THRESHOLD:
                last_moving = time.time() - t_stop
            time.sleep(period)
        final = self.snapshot()
        return triggered, spin_elapsed, at_stop, final, rate, last_moving

    # ------------------------------------------------------------------- main
    def run(self, args):
        time.sleep(0.5)   # let the publisher connect
        if not self.wait_for_imu():
            return
        if not self.calibrate(args.cal_seconds):
            return
        if args.cal_only:
            return

        triggered, elapsed, at_stop, final, rate, last_moving = self.spin_test(
            args.cmd, args.target, args.timeout)

        log = self.get_logger().info
        coast = final['gyro'] - at_stop['gyro']

        log('================ RESULT ================')
        if triggered:
            log(f'Gyro reached {args.target:.0f} deg after {elapsed:.2f} s.')
        else:
            self.get_logger().warn(
                f'Gyro never reached {args.target:.0f} deg in {args.timeout:.0f} s. '
                f'If the robot did not move, the command is below the floor/deadband.')

        log(f'At stop command : gyro={at_stop["gyro"]:.1f} deg, firmware={at_stop["fw"]:.1f} deg')
        log(f'After coasting  : gyro={final["gyro"]:.1f} deg, firmware={final["fw"]:.1f} deg')
        log(f'Coast (gyro)    : {coast:+.1f} deg')
        log(f'Rate before stop: {rate:.1f} deg/s (over the last {RATE_WINDOW:.1f} s)')
        if rate > 10.0:
            log(f'Suggested coast_time = coast / rate = {coast / rate:.2f} s')
        log(f'Gyro above {MOVING_THRESHOLD:.0f} deg/s until {last_moving:.2f} s after the stop command')
        if triggered:
            log(f'Overshoot (gyro): {final["gyro"] - args.target:+.1f} deg past target')

        if abs(final['gyro']) > 5.0:
            ratio = final['fw'] / final['gyro']
            log(f'Firmware / gyro : {ratio:.2f}  (1.00 means they agree)')
        else:
            log('Robot barely rotated, so no firmware/gyro ratio.')

        if elapsed > 0:
            log(f'IMU stream      : {at_stop["msgs"] / elapsed:.0f} msgs/s, '
                f'{at_stop["distinct"] / elapsed:.0f} distinct yaw values/s')

        if not args.no_prompt:
            try:
                answer = input(
                    '\nHow many degrees did the robot ACTUALLY turn in total '
                    '(Enter to skip)? ').strip()
            except EOFError:
                answer = ''
            if answer:
                try:
                    actual = float(answer)
                    log(f'Measured {actual:.1f} deg  vs  gyro {final["gyro"]:.1f} deg  '
                        f'vs  firmware {final["fw"]:.1f} deg')
                    if abs(final['gyro']) > 5.0 and actual != 0.0:
                        log(f'gyro/actual = {final["gyro"] / actual:.2f}   '
                            f'firmware/actual = {final["fw"] / actual:.2f}')
                except ValueError:
                    log('Could not parse that number, skipping.')


def parse_args():
    parser = argparse.ArgumentParser(description='IMU yaw tester')
    parser.add_argument('--cmd', type=float, default=0.5,
                        help='in-place turn command, same magnitude on both wheels')
    parser.add_argument('--target', type=float, default=90.0,
                        help='stop when integrated gyro yaw reaches this (degrees)')
    parser.add_argument('--timeout', type=float, default=10.0,
                        help='give up spinning after this many seconds')
    parser.add_argument('--cal-seconds', type=float, default=CALIBRATION_SECONDS,
                        help='how long to hold still to measure gyro bias (60 for a good value)')
    parser.add_argument('--cal-only', action='store_true',
                        help='measure gyro bias, then exit without spinning')
    parser.add_argument('--no-prompt', action='store_true',
                        help='skip the "how far did it actually turn" question')
    return parser.parse_args(remove_ros_args(sys.argv)[1:])


def main():
    rclpy.init(args=sys.argv)
    args = parse_args()

    node = ImuTester()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        node.run(args)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop(0.5)
        except Exception:
            pass
        executor.shutdown()
        spin_thread.join(timeout=2.0)   # let the executor thread exit cleanly
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()