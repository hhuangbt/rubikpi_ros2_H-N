#!/usr/bin/env python3
"""
Command-to-turn-rate tester.

Runs a sweep of (left, right) wheel command pairs, holds each for a few
seconds, and measures the steady-state turn rate from the gyro.  Then fits

    omega = k_omega * (L - R) + offset

so the trajectory code can invert it:

    L = v_cmd + 0.5 * omega / k_omega
    R = v_cmd - 0.5 * omega / k_omega

Each run CURVES, so give the robot open floor (about 2x2 m).  The robot
returns nothing to its starting pose between runs - reposition it by hand
if it drifts toward an obstacle.

Requires motor_controller_node to be running (it owns the serial port and
publishes /imu_data).

Usage:
    python3 omega_tester.py                 # default sweep, 2 s per pair
    python3 omega_tester.py --hold 3.0
    python3 omega_tester.py --pairs "0.42,0.42 0.42,0.20 0.42,-0.42"
    python3 omega_tester.py --no-pause      # do not wait for Enter between pairs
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

PUBLISH_HZ = 20.0           # must stay above the motor node's 0.15 s timeout
GYRO_BIAS = -0.36           # deg/s, from the 60 s still measurement
SETTLE_FRACTION = 0.4       # ignore this fraction of each run while it spins up

# Left held at 0.42 (the turn command), right swept from equal to fully reversed.
DEFAULT_PAIRS = [
    (0.42, 0.42),
    (0.42, 0.30),
    (0.42, 0.20),
    (0.42, 0.10),
    (0.42, 0.00),
    (0.42, -0.20),
    (0.42, -0.42),
]


class OmegaTester(Node):
    def __init__(self):
        super().__init__('omega_tester')

        self.pub = self.create_publisher(Float32MultiArray, 'motor_commands', 10)
        self.create_subscription(Imu, 'imu_data', self.imu_cb, 50)

        self.lock = threading.Lock()
        self.have_imu = False
        self.gz = 0.0               # deg/s, bias corrected
        self.samples = []           # (time, gz) collected while recording
        self.recording = False

    # ------------------------------------------------------------------ IMU
    def imu_cb(self, msg):
        gz = msg.angular_velocity.z - GYRO_BIAS
        with self.lock:
            self.have_imu = True
            self.gz = gz
            if self.recording:
                self.samples.append((time.time(), gz))

    # ---------------------------------------------------------------- motors
    def send(self, left, right):
        msg = Float32MultiArray()
        msg.data = [float(left), float(right)]
        self.pub.publish(msg)

    def stop(self, seconds=0.5):
        period = 1.0 / PUBLISH_HZ
        end = time.time() + seconds
        while rclpy.ok() and time.time() < end:
            self.send(0.0, 0.0)
            time.sleep(period)

    def wait_for_imu(self, timeout=10.0):
        self.get_logger().info('Waiting for /imu_data ...')
        start = time.time()
        while rclpy.ok():
            with self.lock:
                if self.have_imu:
                    break
            if time.time() - start > timeout:
                self.get_logger().error(
                    'No /imu_data. Is motor_controller_node running?')
                return False
            time.sleep(0.05)
        self.get_logger().info('IMU data received.')
        return True

    # ----------------------------------------------------------------- sweep
    def measure_pair(self, left, right, hold):
        """Hold one command pair and return its steady-state turn rate."""
        self.get_logger().info(
            f'L={left:+.2f}, R={right:+.2f}, diff={left - right:+.2f}, '
            f'holding {hold:.1f} s')

        with self.lock:
            self.samples = []
            self.recording = True

        period = 1.0 / PUBLISH_HZ
        t0 = time.time()
        while rclpy.ok() and time.time() - t0 < hold:
            self.send(left, right)
            time.sleep(period)

        with self.lock:
            self.recording = False
            data = list(self.samples)
        self.stop(0.8)

        # Drop the spin-up portion so we measure the steady rate, not the ramp.
        if data:
            cutoff = t0 + hold * SETTLE_FRACTION
            steady = [g for t, g in data if t >= cutoff]
        else:
            steady = []

        if len(steady) < 5:
            self.get_logger().warn('  too few samples, skipping this pair')
            return None

        mean = statistics.fmean(steady)
        sd = statistics.pstdev(steady)
        self.get_logger().info(
            f'  omega = {mean:+.1f} deg/s ({math.radians(mean):+.3f} rad/s), '
            f'sd={sd:.1f}, n={len(steady)}')
        return mean

    def run_sweep(self, pairs, hold, pause):
        results = []
        for left, right in pairs:
            if pause:
                try:
                    input(f'\nPosition the robot, then press Enter for '
                          f'L={left:+.2f} R={right:+.2f} ... ')
                except EOFError:
                    pass
            omega = self.measure_pair(left, right, hold)
            if omega is not None:
                results.append((left, right, omega))
            time.sleep(0.5)
        return results

    def report(self, results):
        log = self.get_logger().info
        log('')
        log('=================== RESULTS ===================')
        log('   L      R     diff     omega(deg/s)  omega(rad/s)')
        for left, right, omega in results:
            log(f' {left:+.2f}  {right:+.2f}   {left - right:+.2f}      '
                f'{omega:+8.1f}      {math.radians(omega):+7.3f}')

        if len(results) < 2:
            log('Not enough points to fit.')
            return

        # Least squares fit of omega (rad/s) against the command difference.
        xs = [left - right for left, right, _ in results]
        ys = [math.radians(omega) for _, _, omega in results]
        n = len(xs)
        mx = statistics.fmean(xs)
        my = statistics.fmean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx == 0.0:
            log('All command differences identical, cannot fit.')
            return
        k = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        offset = my - k * mx

        # R^2, so you can see whether a straight line actually describes it.
        ss_res = sum((y - (k * x + offset)) ** 2 for x, y in zip(xs, ys))
        ss_tot = sum((y - my) ** 2 for y in ys)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')

        log('')
        log(f'Fit: omega = {k:.3f} * (L - R) + {offset:+.3f}   (rad/s, R^2={r2:.3f})')
        log(f'  k_omega   = {k:.3f} rad/s per unit of command difference')
        log(f'  offset    = {offset:+.3f} rad/s  (drift when L == R; '
            f'large means the wheels are mismatched)')
        if abs(k) > 1e-6:
            log('  To ask for a turn rate w (rad/s) at base speed v:')
            log(f'      half = 0.5 * (w - ({offset:+.3f})) / {k:.3f}')
            log('      L = v + half      R = v - half')
        if r2 < 0.95:
            log('  R^2 is low: the response is not a straight line over this '
                'range, so fit only the span you will actually drive in.')


def parse_pairs(text):
    pairs = []
    for token in text.split():
        left, right = token.split(',')
        pairs.append((float(left), float(right)))
    return pairs


def parse_args():
    parser = argparse.ArgumentParser(description='Command to turn-rate tester')
    parser.add_argument('--hold', type=float, default=2.0,
                        help='seconds to hold each command pair')
    parser.add_argument('--pairs', type=str, default=None,
                        help='space separated L,R pairs, e.g. "0.42,0.42 0.42,0.20"')
    parser.add_argument('--no-pause', action='store_true',
                        help='do not wait for Enter between pairs')
    return parser.parse_args(remove_ros_args(sys.argv)[1:])


def main():
    rclpy.init(args=sys.argv)
    args = parse_args()
    pairs = parse_pairs(args.pairs) if args.pairs else DEFAULT_PAIRS

    node = OmegaTester()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        time.sleep(0.5)                      # let the publisher connect
        if node.wait_for_imu():
            results = node.run_sweep(pairs, args.hold, not args.no_pause)
            node.report(results)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop(0.5)
        except Exception:
            pass
        executor.shutdown()
        spin_thread.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()