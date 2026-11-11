#!/usr/bin/env python3
"""
Calibration + sanity tests, using a visible AprilTag as the ground-truth reference.
You never have to place the robot precisely: every result is a BEFORE/AFTER
comparison of what the tag sees, versus what the gyro / dead reckoning claims.

Setup: robot on the floor, camera facing tag `tag` (default 0), 1.3-1.8 m away,
with ~1 m clear space in front and behind it.  It will spin in place and drive
~0.8 m forward/back.  Ctrl+C stops it.

Run (after sourcing install/setup.bash):
  python3 -m waypoint_follower.calibrate
  python3 -m waypoint_follower.calibrate --ros-args -p tag:=0 -p quick:=true

Stages:
  A  stationary   gyro bias + noise, tag-fix noise at this range   (-> EKF_Q_YAW, EKF_R_*)
  B  spins        gyro scale vs tag, turn-rate model, L/R asymmetry (-> gyro scale, tw_multiplier)
  C  straight     speed scale, veer, lateral drift                  (-> forward_speed_mps, right_forward_scale, EKF_Q_POS)
  D  view angle   bearing accuracy vs how far off the camera axis a tag is. Two tags (tag, tag2)
                  stand side by side tag_gap m apart; the robot turns in steps so the pair slides
                  across the image. The measured gap between them should stay tag_gap everywhere.
                  python3 -m waypoint_follower.calibrate --ros-args -p stages:=D -p tag2:=1 -p tag_gap:=0.60
  F  wheel fit    raw motor commands -> measured wheel speeds; fits the deadzone wheel model
                  (-> WHEEL_DRIVE_LEFT/RIGHT, WHEEL_TURN_LEFT/RIGHT). Drives ~0.5 m forward/back per
                  command level toward/away from the tag, then spins in place both ways.

Choose stages (stage A always runs first) and the wheel model used for B/C/D motions:
  python3 -m waypoint_follower.calibrate --ros-args -p stages:=F -p model:=ratio
  python3 -m waypoint_follower.calibrate --ros-args -p stages:=CB          # check the fitted model
Use model:=ratio for the first stage F run: the deadzone values are not fitted yet, and
realign() needs turns that actually move the robot.
"""
import json
import math
import statistics as st
import threading
import time

import rclpy
import tf2_ros
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Imu
from std_msgs.msg import Float32MultiArray

from waypoint_follower.core import config as cfg
from waypoint_follower.core import utils
from waypoint_follower.core.kinematics import make_kinematics, RatioKinematics
from waypoint_follower.estimation.tag_localization import pose_from_tag

TWO_PI = 2.0 * math.pi
COAST = 0.10          # s, same idea as cfg.COAST_TIME
SETTLE = 0.6          # s, ignore the first part of a raw-command run (motors spinning up)
RUN_DIST = 0.35       # m, how far each stage C / F run drives (then it comes back)
CONFIG_MAX_TAG_BEARING = cfg.MAX_TAG_BEARING   # before this script widens it for its own tests


# ---------------------------------------------------------------- pure analysis
def circ_mean(angles):
    return math.atan2(sum(math.sin(a) for a in angles), sum(math.cos(a) for a in angles))


def mean_fix(fixes):
    """fixes: list of (x, y, yaw, rng) -> (x, y, yaw, rng) averaged, or None."""
    if not fixes:
        return None
    return (st.fmean(f[0] for f in fixes), st.fmean(f[1] for f in fixes),
            circ_mean([f[2] for f in fixes]), st.fmean(f[3] for f in fixes))


def spin_scale(gyro_total, yaw_before, yaw_after):
    """
    The tag only tells us the rotation modulo 2*pi; the gyro tells us roughly how many
    turns. Pick the tag-consistent total closest to the gyro total.
    Returns (true_total, scale) where scale = true / gyro  (multiply gyro by it).
    """
    d = utils.wrap_to_pi(yaw_after - yaw_before)
    k = round((gyro_total - d) / TWO_PI)
    true_total = d + TWO_PI * k
    return true_total, true_total / gyro_total


def bearing_to_tag(fix):
    """
    Angle from the robot's heading to the tag (left +), from a fix (x, y, yaw, ...) with the
    tag at (0, 0). The tag's orientation is used to get both x, y and yaw, and the errors
    cancel here, so this is as good as the camera's own bearing to the tag.
    """
    return utils.wrap_to_pi(math.atan2(-fix[1], -fix[0]) - fix[2])


def cam_bearing(tx, tz):
    """Bearing to a tag from the camera (left +), from its camera-frame position."""
    return math.atan2(-tx, tz)


def pair_gap(p0, p1, k=1.0):
    """
    Distance between two tags from their camera-frame positions (tx, tz).
    k: angle correction to try, tan(true bearing) = tan(measured bearing) / k; range kept.
    """
    pts = []
    for tx, tz in (p0, p1):
        rng = math.hypot(tx, tz)
        b = math.atan(math.tan(cam_bearing(tx, tz)) / k)
        pts.append((rng * math.cos(b), rng * math.sin(b)))
    return math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])


def fit_angle_scale(rows, gap):
    """k in tan(measured) = k * tan(true) that makes the measured gaps match the real gap."""
    if not rows:
        return None
    ks = [0.70 + 0.001 * i for i in range(601)]
    cost = lambda k: sum((pair_gap(r['p0'], r['p1'], k) - gap) ** 2 for r in rows)
    return min(ks, key=cost)


def fit_deadzone(points):
    """
    points: [(command, wheel speed m/s)] for runs where the wheel moved.
    Fits speed = slope * (command - deadzone). Returns (deadzone, slope) or None.
    """
    if len(points) < 2 or len({round(c, 4) for c, _ in points}) < 2:
        return None
    cs = [c for c, _ in points]
    vs = [v for _, v in points]
    mc, mv = st.fmean(cs), st.fmean(vs)
    slope = sum((c - mc) * (v - mv) for c, v in points) / sum((c - mc) ** 2 for c in cs)
    if slope <= 0:
        return None
    deadzone = mc - mv / slope
    return deadzone, slope


def run_speed(fixes, t0, t1, heading):
    """
    Robot speed along `heading` during a raw-command run, from the tag fixes taken while it
    moved at steady speed. A line fit over time: camera latency shifts the line, not its slope.
    fixes: [(t_stamp, x, y, yaw, rng)]. Returns (speed m/s, n fixes used) or (None, n).
    """
    steady = [f for f in fixes if t0 + SETTLE <= f[0] <= t1]
    if len(steady) < 3:
        return None, len(steady)
    c, s = math.cos(heading), math.sin(heading)
    ts = [f[0] for f in steady]
    along = [f[1] * c + f[2] * s for f in steady]
    mt, ma = st.fmean(ts), st.fmean(along)
    den = sum((t - mt) ** 2 for t in ts)
    if den <= 0:
        return None, len(steady)
    return sum((t - mt) * (a - ma) for t, a in zip(ts, along)) / den, len(steady)


def _interp(tl, t, idx):
    """tl: list of (t, a, b) sorted by t; linear interpolation of column idx at time t."""
    if t <= tl[0][0]:
        return tl[0][idx]
    for (t0, *v0), (t1, *v1) in zip(tl, tl[1:]):
        if t0 <= t <= t1:
            w = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            return v0[idx - 1] + w * (v1[idx - 1] - v0[idx - 1])
    return tl[-1][idx]


def drive_series(before, tl, fixes):
    """
    before: mean tag fix (x, y, yaw, rng) before the drive.
    tl:     [(t, dead-reckoned distance, gyro yaw change)] sampled during the drive.
    fixes:  [(t_stamp, x, y, yaw, rng)] tag fixes seen DURING and just after the drive.
    Each fix is compared with the dead-reckoning value at that fix's own timestamp, so it does
    not matter if the tag is lost before the robot stops.
    """
    h = before[2]
    rows = []
    total = tl[-1][1]
    t_stop = next((t for t, d, _ in tl if abs(d) >= abs(total) - 1e-6), tl[-1][0])
    for t, x, y, yaw, rng in fixes:
        d = _interp(tl, t, 1)
        if abs(d) < 0.05:
            continue
        dx, dy = x - before[0], y - before[1]
        rows.append(dict(
            t=t, at_rest=t >= t_stop + 0.8, dr=d, along=dx * math.cos(h) + dy * math.sin(h), lateral=-dx * math.sin(h) + dy * math.cos(h),
            tag_dyaw=utils.wrap_to_pi(yaw - h), gyro_dyaw=_interp(tl, t, 2), rng=rng))
    if not rows:
        return dict(error='no tag fixes while moving', dr_total=tl[-1][1], n_fixes=len(fixes))
    # Fixes taken while moving lag the robot (camera + detection latency), which biases any
    # fit over them. The reliable number is the last fix taken once the robot has stopped.
    rest = [r for r in rows if r['at_rest']]
    fin = rest[-1] if rest else None
    if fin is None:
        return dict(error='tag lost before the robot stopped: no at-rest fix', dr_total=total, n_fixes=len(rows), rows=rows)
    return dict(n_fixes=len(rows), dr_total=total, last_dr=fin['dr'], last_range=fin['rng'],
                scale=fin['along'] / fin['dr'], lateral_per_m=fin['lateral'] / fin['dr'],
                tag_yaw_per_m=fin['tag_dyaw'] / fin['dr'], gyro_yaw_per_m=fin['gyro_dyaw'] / fin['dr'], rows=rows)


# ---------------------------------------------------------------- node
class Calibrator(Node):
    def __init__(self):
        super().__init__('calibrate')
        self.declare_parameter('tag', 0)
        self.declare_parameter('quick', False)          # fewer repeats
        self.declare_parameter('stationary_s', 20.0)
        self.declare_parameter('stages', 'DCB')         # stages to run after A, e.g. 'F' or 'CB'
        self.declare_parameter('model', '')             # wheel model for motions; '' = cfg.WHEEL_MODEL
        self.declare_parameter('tag2', 1)               # stage D: second tag, next to `tag`
        self.declare_parameter('tag_gap', 0.60)         # m, stage D: measured distance between the two tag centres
        self.tag_id = int(self.get_parameter('tag').value)          # type: ignore
        self.quick = bool(self.get_parameter('quick').value)
        self.stationary_s = float(self.get_parameter('stationary_s').value)  # type: ignore
        self.stages = str(self.get_parameter('stages').value).upper()
        model = str(self.get_parameter('model').value) or None
        self.tag2_id = int(self.get_parameter('tag2').value)          # type: ignore
        self.tag_gap = float(self.get_parameter('tag_gap').value)     # type: ignore

        self.kin = make_kinematics(model)
        # Every result here is a before/after comparison, so any fixed frame works for the
        # tag: put it at the origin, facing the robot. (No dependency on the tag map.)
        self.tag_world = (0.0, 0.0, math.pi)
        # stage D needs the off-axis fixes that the run-time bearing gate would drop
        cfg.MAX_TAG_BEARING = math.radians(60)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.motor_pub = self.create_publisher(Float32MultiArray, 'motor_commands', 10)
        self.create_subscription(Imu, 'imu_data', self.imu_cb, 10)

        # gyro state (written by the executor thread, read by main)
        self.bias_deg = 0.0
        self.yaw_int = 0.0        # unwrapped, bias-corrected, rad
        self.rate = 0.0           # rad/s
        self.last_t = None
        self.have_imu = False
        self.raw_log = None       # list while recording raw samples
        self.rate_log = None
        self.imu_times = []
        self.gyro_ref = 0.0
        self.heading_ref = 0.0

    # ------------------------------------------------ IMU
    def imu_cb(self, msg):
        raw = msg.angular_velocity.z                  # deg/s (same convention as Pose.imu_update)
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.have_imu = True
        if self.raw_log is not None:
            self.raw_log.append(raw)
        if self.last_t is None:
            self.last_t = t
            return
        dt = t - self.last_t
        self.last_t = t
        if not (0.0 < dt < 0.2):
            return
        self.rate = math.radians(raw - self.bias_deg)
        self.yaw_int += self.rate * dt
        if self.rate_log is not None:
            self.rate_log.append(self.rate)
        self.imu_times.append(dt)

    # ------------------------------------------------ motors
    def motor(self, left, right):
        m = self.kin.motor_cmd_max
        msg = Float32MultiArray()
        msg.data = [float(utils.clip(left, -m, m)), float(utils.clip(right, -m, m))]
        self.motor_pub.publish(msg)

    def stop(self, seconds=0.8):
        end = time.time() + seconds
        while time.time() < end:
            self.motor(0.0, 0.0)
            time.sleep(0.02)

    # ------------------------------------------------ tag
    def poll_fix(self):
        """Latest fix from the chosen tag as (key, x, y, yaw, rng), or None."""
        try:
            tf_msg = self.tf_buffer.lookup_transform(
                cfg.CAMERA_FRAME, f"{cfg.TAG_FRAME_PREFIX}{self.tag_id}", rclpy.time.Time())  # type: ignore
        except Exception:
            return None
        stamp = tf_msg.header.stamp
        age = (self.get_clock().now() - rclpy.time.Time.from_msg(stamp)).nanoseconds * 1e-9  # type: ignore
        if age > cfg.MAX_TAG_AGE:
            return None
        est = pose_from_tag(tf_msg, self.tag_world)
        if est is None:
            return None
        return ((stamp.sec, stamp.nanosec),) + tuple(est) + (tf_msg.transform.translation.z,)

    def poll_raw(self, tag_id):
        """Latest position of a tag in the camera frame as (key, tx, tz), or None. No pose, no gates."""
        try:
            tf_msg = self.tf_buffer.lookup_transform(
                cfg.CAMERA_FRAME, f"{cfg.TAG_FRAME_PREFIX}{tag_id}", rclpy.time.Time())  # type: ignore
        except Exception:
            return None
        stamp = tf_msg.header.stamp
        age = (self.get_clock().now() - rclpy.time.Time.from_msg(stamp)).nanoseconds * 1e-9  # type: ignore
        if age > cfg.MAX_TAG_AGE:
            return None
        t = tf_msg.transform.translation
        return (stamp.sec, stamp.nanosec), t.x, t.z

    def pair_ref(self, seconds=3.0):
        """Mean camera-frame (tx, tz) of both stage D tags over `seconds`, or None if either is missing."""
        found = {self.tag_id: ([], set()), self.tag2_id: ([], set())}
        end = time.time() + seconds
        while time.time() < end:
            for tag_id, (out, seen) in found.items():
                f = self.poll_raw(tag_id)
                if f is not None and f[0] not in seen:
                    seen.add(f[0])
                    out.append(f[1:])
            time.sleep(0.02)
        means = []
        for out, _ in found.values():
            if not out:
                return None
            means.append((st.fmean(f[0] for f in out), st.fmean(f[1] for f in out)))
        return means[0], means[1]

    def collect(self, seconds):
        seen, out = set(), []
        end = time.time() + seconds
        while time.time() < end:
            f = self.poll_fix()
            if f is not None and f[0] not in seen:
                seen.add(f[0])
                out.append(f[1:])
            time.sleep(0.02)
        return out

    def ref_fix(self, seconds=3.5):
        fx = self.collect(seconds)
        return mean_fix(fx), len(fx)

    # ------------------------------------------------ motions
    def spin(self, angle, cmd=None):
        """Closed loop on the gyro. Returns the gyro-measured rotation in rad."""
        cmd = cmd or self.kin.turn_cmd
        sign = 1.0 if angle > 0 else -1.0
        start = self.yaw_int
        t0 = time.time()
        rates = []
        while time.time() - t0 < 25.0:
            done = self.yaw_int - start
            remaining = abs(angle) - sign * done
            if remaining <= abs(self.rate) * COAST:
                break
            self.motor(-sign * cmd, sign * cmd)
            if abs(self.rate) > 0.5:
                rates.append(abs(self.rate))
            time.sleep(0.01)
        self.stop(1.0)
        return self.yaw_int - start, (st.fmean(rates) if rates else float('nan'))

    def drive(self, distance, v):
        """
        Open-loop dead-reckoned drive, 0.7 m/s^2 ramp. Samples DR, gyro yaw and every new tag fix
        while moving (and for 2 s after stopping). Returns (timeline, fixes).
        """
        sign = 1.0 if distance > 0 else -1.0
        start_yaw = self.yaw_int
        dr, t0, last = 0.0, time.time(), time.time()
        tl, fixes, seen = [], [], set()

        def sample(now):
            tl.append((now, dr, self.yaw_int - start_yaw))
            f = self.poll_fix()
            if f is not None and f[0] not in seen:
                seen.add(f[0])
                fixes.append((f[0][0] + f[0][1] * 1e-9,) + f[1:])

        while abs(dr) < abs(distance) and time.time() - t0 < 15:
            now = time.time()
            dt, last = now - last, now
            vc = sign * min(v, 0.7 * (now - t0) + 0.08)
            l, r = self.kin.to_wheels(vc, 0.0)
            self.motor(l, r)
            dr += vc * dt
            sample(now)
            time.sleep(0.02)
        end = time.time() + 2.0
        while time.time() < end:
            self.motor(0.0, 0.0)
            sample(time.time())
            time.sleep(0.02)
        return tl, fixes

    # ------------------------------------------------ stages
    def stage_a(self, rep):
        self.get_logger().info(f'[A] stationary {self.stationary_s:.0f}s: keep hands off')
        self.raw_log = []
        self.rate_log = []
        t0 = time.time()
        fixes = self.collect(self.stationary_s)
        dur = time.time() - t0
        raw, self.raw_log, self.rate_log = self.raw_log, None, None
        if len(raw) < 50:
            rep['A'] = dict(error='too few IMU samples')
            return
        bias = st.fmean(raw)
        sd_deg = st.pstdev(raw)
        n = len(raw)
        dt = dur / n
        a = dict(gyro_samples=n, gyro_hz=n / dur, gyro_bias_deg_s=bias, gyro_std_deg_s=sd_deg,
                 q_yaw_suggest=math.radians(sd_deg) * math.sqrt(dt))
        # bias drift: first half vs second half
        h = n // 2
        a['gyro_bias_drift_deg_s'] = st.fmean(raw[h:]) - st.fmean(raw[:h])
        if len(fixes) >= 4:
            xs, ys, yaws, rs = zip(*fixes)
            yaw_c = circ_mean(yaws)
            a.update(fixes=len(fixes), range=st.fmean(rs), x=st.fmean(xs), y=st.fmean(ys), yaw=yaw_c,
                     std_x=st.pstdev(xs), std_y=st.pstdev(ys),
                     std_yaw=st.pstdev([utils.wrap_to_pi(v - yaw_c) for v in yaws]))
        else:
            a['fixes'] = len(fixes)
            a['warning'] = 'tag not seen enough: check distance (<=2 m) and that it faces the camera'
        rep['A'] = a
        self.bias_deg = bias         # use the fresh bias for everything after this
        self.yaw_int = 0.0
        self.gyro_ref = 0.0                      # gyro heading when the tag was dead ahead
        self.heading_ref = a.get('yaw', 0.0)     # what the tag said that heading was
        self.get_logger().info(f'[A] {json.dumps(a, default=float)}')

    def stage_b(self, rep):
        runs = [('ccw_360', [TWO_PI]), ('cw_360', [-TWO_PI]),
                ('ccw_4x90', [math.pi / 2] * 4), ('cw_4x90', [-math.pi / 2] * 4)]
        if self.quick:
            runs = runs[:2]
        out = {}
        for name, steps in runs:
            self.realign()
            before, nb = self.ref_fix()
            if before is None:
                out[name] = dict(error='tag not visible before')
                continue
            y_before = self.yaw_int
            rates = []
            for a in steps:
                _, r = self.spin(a)
                rates.append(r)
                time.sleep(0.4)
            after, na = self.ref_fix()
            if after is None:
                # Spin ended outside the camera's view. Rotate back by the gyro (this rotation
                # is part of the gyro total below, so the comparison stays valid) and look again.
                self.spin(utils.wrap_to_pi(y_before - self.yaw_int))
                after, na = self.ref_fix()
            if after is None:
                out[name] = dict(error='tag not visible after', gyro_total_deg=math.degrees(self.yaw_int - y_before))
                continue
            total = self.yaw_int - y_before
            true_total, scale = spin_scale(total, before[2], after[2])
            res = dict(gyro_total_deg=math.degrees(total), tag_total_deg=math.degrees(true_total),
                       shift_cm=100 * math.hypot(after[0] - before[0], after[1] - before[1]),
                       before_xy=before[:2], after_xy=after[:2],
                       scale=scale, mean_rate_rad_s=(st.fmean([r for r in rates if r == r]) if any(r == r for r in rates) else float("nan")))
            out[name] = res
            self.get_logger().info(f'[B] {name}: {json.dumps(res, default=float)}')
        rep['B'] = out

    def stage_d(self, rep):
        """
        Bearing accuracy vs viewing angle, with two tags as the ruler. Their real gap (tag_gap) never
        changes, wherever the robot is, so the robot centre shifting while it turns does not matter.
        Turn in 10 deg steps each way so the pair slides across the image; at each step compare the
        measured gap with the real one. A gap that shrinks/grows off-axis means bearings read too small/big.
        """
        pair = self.pair_ref()
        if pair is None:
            rep['D'] = dict(error=f'tags {self.tag_id} and {self.tag2_id} not both visible at the start')
            return
        mid = (cam_bearing(*pair[0]) + cam_bearing(*pair[1])) / 2
        if abs(mid) > math.radians(5):              # centre the pair in the image first
            self.spin(mid)
            time.sleep(0.3)
        g0 = self.yaw_int
        rows = []

        def record():
            pair = self.pair_ref()
            if pair is None:
                return False
            b0, b1 = (math.degrees(cam_bearing(*p)) for p in pair)
            row = dict(gyro_deg=math.degrees(self.yaw_int - g0), p0=pair[0], p1=pair[1],
                       bearing0_deg=b0, bearing1_deg=b1, outer_deg=max(b0, b1, key=abs),
                       gap=pair_gap(*pair))
            rows.append(row)
            self.get_logger().info(f"[D] turned {row['gyro_deg']:+.1f} deg: tags at {b0:+.1f} / {b1:+.1f} deg, "
                                   f"gap {row['gap'] * 100:.1f} cm (real {self.tag_gap * 100:.1f})")
            return True

        record()
        for direction in (-1.0, 1.0):
            if direction > 0:
                self.spin(g0 - self.yaw_int)          # back to the start heading, by the gyro
                time.sleep(0.3)
            misses = 0
            for _ in range(7):
                self.spin(direction * math.radians(10))
                time.sleep(0.3)
                if record():
                    misses = 0
                else:
                    misses += 1
                    if misses >= 2:
                        break
        self.spin(g0 - self.yaw_int)
        rep['D'] = dict(gap=self.tag_gap, rows=sorted(rows, key=lambda r: r['outer_deg']))

    def raw_run(self, left, right, seconds, min_range=0.45):
        """
        Hold raw motor commands for `seconds` (no wheel model involved). Records tag fixes and the
        gyro rate after the motors have spun up. Stops early if driving too close to the tag.
        Returns (fixes, t_start, t_stop, rates).
        """
        fixes, seen, rates = [], set(), []
        t0 = time.time()
        while time.time() - t0 < seconds:
            self.motor(left, right)
            f = self.poll_fix()
            if f is not None and f[0] not in seen:
                seen.add(f[0])
                fixes.append((f[0][0] + f[0][1] * 1e-9,) + f[1:])
                if left > 0 and right > 0 and f[4] < min_range:
                    break
            if time.time() - t0 >= SETTLE:
                rates.append(self.rate)
            time.sleep(0.02)
        t1 = time.time()
        self.stop(1.0)
        return fixes, t0, t1, rates

    def stage_f(self, rep):
        """
        Fit the deadzone wheel model from raw commands.
        Driving: both wheels get the same command c. Tag fixes give the robot speed v, the gyro
        gives the turn rate w it drifts with, and together they split into wheel speeds:
            v_left = v - w * b / 2,   v_right = v + w * b / 2
        Turning: wheels get -c / +c. The gyro rate w gives the wheel speed w * b / 2.
        Each wheel's (command, speed) points are fitted with speed = slope * (command - deadzone).
        """
        b = cfg.WHEEL_BASE
        drive_cmds = [0.12, 0.24] if self.quick else [0.10, 0.14, 0.18, 0.24, 0.30]
        turn_cmds = [0.25, 0.35] if self.quick else [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
        drive_rows, turn_rows = [], []

        for c in drive_cmds:
            forward_time = None
            for direction in (1.0, -1.0):
                if direction > 0:
                    self.realign()
                elif forward_time is None:      # forward run didn't happen: backing up would only lose the tag
                    drive_rows.append(dict(cmd=c, dir=direction, error='skipped (no forward run)'))
                    continue
                before, _ = self.ref_fix(3.0)
                if before is None:
                    drive_rows.append(dict(cmd=c, dir=direction, error='tag not visible before'))
                    continue
                # forward: about RUN_DIST, using the current model's speed guess (1.2-2.5 s)
                # back up for as long as it drove forward, so it ends where this command level started
                guess = abs(self.kin.from_wheels(c, c)[0])
                run_time = min(2.5, max(1.2, RUN_DIST / guess)) if guess > 0.02 else 2.5
                seconds = run_time if direction > 0 else forward_time
                fixes, t0, t1, rates = self.raw_run(direction * c, direction * c, seconds)
                if direction > 0:
                    forward_time = t1 - t0
                # direction of travel from the fixes themselves (not the tag's unreliable orientation)
                travel = math.atan2(fixes[-1][2] - before[1], fixes[-1][1] - before[0]) if fixes else 0.0
                v, n = run_speed(fixes, t0, t1, travel)
                if v is not None:
                    v *= direction
                else:
                    after, _ = self.ref_fix(3.0)      # fallback: at-rest displacement over the run time
                    if after is None:
                        drive_rows.append(dict(cmd=c, dir=direction, error='tag lost'))
                        continue
                    moved = math.hypot(after[0] - before[0], after[1] - before[1])
                    v = direction * moved / max(t1 - t0 - 0.2, 0.1)
                w = st.fmean(rates) if rates else 0.0
                row = dict(cmd=c, dir=direction, v=v, omega=w,
                           v_left=v - w * b / 2, v_right=v + w * b / 2, n_fixes=n)
                drive_rows.append(row)
                self.get_logger().info(f'[F] drive cmd {direction * c:+.2f}: v {v:+.3f} m/s, w {w:+.3f} rad/s ({n} fixes)')

        self.realign()
        for c in turn_cmds:
            for direction in (1.0, -1.0):           # left then right, so it ends near the start heading
                _, t0, t1, rates = self.raw_run(-direction * c, direction * c, 1.5)
                w = st.fmean(rates) if rates else 0.0
                turn_rows.append(dict(cmd=c, dir=direction, omega=w, wheel_speed=abs(w) * b / 2))
                self.get_logger().info(f'[F] turn cmd {direction * c:+.2f}: w {w:+.3f} rad/s')
        self.realign()

        moved = [r for r in drive_rows if 'v' in r and abs(r['v']) > 0.02]
        turned = [r for r in turn_rows if abs(r['omega']) > 0.1]
        rep['F'] = dict(
            drive=drive_rows, turn=turn_rows,
            drive_left=fit_deadzone([(r['cmd'], abs(r['v_left'])) for r in moved]),
            drive_right=fit_deadzone([(r['cmd'], abs(r['v_right'])) for r in moved]),
            turn_both=fit_deadzone([(r['cmd'], r['wheel_speed']) for r in turned]),
            stalled_drive=[r['cmd'] for r in drive_rows if 'v' in r and abs(r['v']) <= 0.02],
            stalled_turn=[r['cmd'] for r in turn_rows if abs(r['omega']) <= 0.1],
        )

    def realign(self, tol=math.radians(10)):
        """
        Get the tag back in view. The robot cannot turn finer than ~10-15 deg (the turn
        overshoots), so the goal is only 'roughly facing the tag', not an exact heading:
        every test below is a before/after comparison and does not need exact alignment.
        """
        for _ in range(4):
            fx, _ = self.ref_fix(1.8)
            if fx is None:
                err = utils.wrap_to_pi(self.gyro_ref - self.yaw_int)   # tag lost: go by the gyro
            else:
                err = bearing_to_tag(fx)
                if abs(err) < tol:
                    return True
            self.spin(err)
            time.sleep(0.3)
        fx, _ = self.ref_fix(1.8)
        if fx is None:
            self.get_logger().warn('realign: tag still not in view')
        return fx is not None

    def wait_for_tag(self, timeout=90.0):
        """Block until the tag is seen on 3 fixes in a row, telling the person what to fix."""
        t0, last_msg, n = time.time(), 0.0, 0
        seen = set()
        while time.time() - t0 < timeout:
            f = self.poll_fix()
            if f is not None and f[0] not in seen:
                seen.add(f[0])
                n += 1
                if n >= 3:
                    return True
            if time.time() - last_msg > 5.0:
                last_msg = time.time()
                self.get_logger().info(
                    f'Waiting to see tag {self.tag_id}: face the camera at it, 1.1-1.4 m away, tag square-on '
                    f'({n}/3 fixes)')
            time.sleep(0.05)
        return False

    def stage_c(self, rep):
        out = {}
        self.realign()
        before, _ = self.ref_fix()
        if before is None:
            rep['C'] = dict(error='tag not visible')
            return
        dist = min(RUN_DIST, before[3] - 0.45)
        if dist < 0.25:
            rep['C'] = dict(error=f'too close to the tag (range {before[3]:.2f} m); start >= 0.8 m away')
            return
        # The real run slows to V_MIN near each goal, so the low speeds matter most.
        speeds = [0.12, 0.35] if self.quick else [0.12, 0.2, 0.28, 0.35]
        for v in speeds:
            for name, d in (('fwd', dist), ('back', -dist)):
                if name == 'fwd':
                    self.realign()
                b, _ = self.ref_fix(3.0)
                if b is None:
                    out[f'{name}_{v}'] = dict(error='tag lost before')
                    continue
                tl, fixes = self.drive(d, v)
                res = drive_series(b, tl, fixes)
                res['start_range'] = b[3]
                res['start_xy'] = (b[0], b[1])
                out[f'{name}_{v}'] = res
                brief = {k: val for k, val in res.items() if k != 'rows'}
                self.get_logger().info(f'[C] {name} v={v}: {json.dumps(brief, default=float)}')
        rep['C'] = out


# ---------------------------------------------------------------- report
def summarize(rep, kin):
    L = ['', '=' * 64, 'CALIBRATION SUMMARY', '=' * 64]
    A = rep.get('A', {})
    if 'error' in A:
        L.append(f"A: {A['error']}")
    elif A:
        L.append(f"A  gyro: bias {A['gyro_bias_deg_s']:+.3f} deg/s (cfg assumes -0.041), noise {A['gyro_std_deg_s']:.3f} deg/s, "
                 f"rate {A['gyro_hz']:.0f} Hz, bias drift over run {A['gyro_bias_drift_deg_s']:+.3f} deg/s")
        L.append(f"   -> EKF_Q_YAW from noise alone ~ {A['q_yaw_suggest']:.4f} rad/sqrt(s) "
                 f"(real value is larger; it must also cover scale error, see B)")
        if 'std_x' in A:
            L.append(f"   tag fix at {A['range']:.2f} m: std x {A['std_x']*100:.1f} cm, y {A['std_y']*100:.1f} cm, "
                     f"yaw {math.degrees(A['std_yaw']):.1f} deg   ({A['fixes']} fixes)")
            L.append(f"   -> compare with EKF_R_POS_BASE+PER_M*range = {cfg.EKF_R_POS_BASE + cfg.EKF_R_POS_PER_M * A['range']:.3f} m, "
                     f"EKF_R_YAW = {cfg.EKF_R_YAW_BASE + cfg.EKF_R_YAW_PER_M * A['range']:.3f} rad")
        else:
            L.append(f"   {A.get('warning', '')}")
    B = rep.get('B', {})
    sc = {k: v['scale'] for k, v in B.items() if 'scale' in v}
    for k, v in B.items():
        if 'scale' in v:
            L.append(f"B  {k:9s} gyro {v['gyro_total_deg']:7.1f} deg   tag says {v['tag_total_deg']:7.1f} deg   "
                     f"scale {v['scale']:.3f}   robot centre moved {v['shift_cm']:.0f} cm")
        else:
            L.append(f"B  {k:9s} {v.get('error')}")
    if sc:
        mean_scale = st.fmean(sc.values())
        spread = max(sc.values()) - min(sc.values())
        L.append(f"   -> gyro scale (true/gyro) mean {mean_scale:.3f}, run-to-run spread {spread:.3f}")
        if abs(mean_scale - 1) <= max(0.03, spread / 2):
            L.append("   -> within the scatter of the test: treat the gyro as correct, no scale factor needed")
        else:
            L.append("   -> consistently off: add cfg.GYRO_SCALE and multiply the gyro rate by it")
        shifts = [v['shift_cm'] for v in B.values() if 'shift_cm' in v]
        L.append(f"   -> turning 'in place' moves the robot centre {st.fmean(shifts):.0f} cm on average per test; "
                 f"dead reckoning assumes 0")
        rates = [v['mean_rate_rad_s'] for k, v in B.items() if 'scale' in v and k.endswith('360')]
        if rates and isinstance(kin, RatioKinematics):
            cmd = kin.turn_cmd
            model = abs(kin.from_wheels(-cmd, cmd)[1])
            true_rate = st.fmean(rates) * mean_scale
            L.append(f"   spin rate at cmd {cmd}: measured {true_rate:.2f} rad/s vs model {model:.2f} rad/s "
                     f"-> kinematics tw_multiplier {kin.tw_multiplier} -> {kin.tw_multiplier * model / true_rate:.2f}")
    C = rep.get('C', {})
    if 'error' in C:
        L.append(f"C: {C['error']}")
    D = rep.get('D', {})
    if 'error' in D:
        L.append(f"D: {D['error']}")
    elif D.get('rows'):
        gap = D['gap']
        L.append(f"D  bearing accuracy: two tags {gap * 100:.1f} cm apart, robot turned so they slide across the image")
        L.append("     outer tag deg | tag bearings (deg) | measured gap (cm) | gap error (cm)")
        for r in D['rows']:
            L.append(f"     {r['outer_deg']:+13.1f} | {r['bearing0_deg']:+6.1f} / {r['bearing1_deg']:+6.1f}    | "
                     f"{r['gap'] * 100:17.1f} | {(r['gap'] - gap) * 100:+6.1f}")
        k_all = fit_angle_scale(D['rows'], gap)
        k_left = fit_angle_scale([r for r in D['rows'] if r['outer_deg'] > 0], gap)
        k_right = fit_angle_scale([r for r in D['rows'] if r['outer_deg'] < 0], gap)
        fmt = lambda k: f"{k:.3f}" if k is not None else "n/a"
        L.append(f"   -> angle error tan(measured) = k * tan(true): k = {fmt(k_all)} "
                 f"(left {fmt(k_left)}, right {fmt(k_right)}); 1.000 = bearings already right")
        # does one k explain the data? gap error left over after correcting with it
        left_over = [abs(pair_gap(r['p0'], r['p1'], k_all) - gap) for r in D['rows']]
        L.append(f"   -> gap error after correcting with k = {k_all:.3f}: worst {max(left_over) * 100:.1f} cm "
                 f"(small = a constant k is the whole story)")
        # every distance too long/short by one factor (wrong tag size or focal length): bearings fine
        scale = st.fmean(r['gap'] for r in D['rows']) / gap
        left_over = [abs(r['gap'] / scale - gap) for r in D['rows']]
        L.append(f"   -> or: all distances x{scale:.3f} (bearings right): worst gap error after {max(left_over) * 100:.1f} cm. "
                 f"If this fits better, set the tag size in tags_36h11.yaml to (current size) / {scale:.3f}")
        # one tag's sideways error without correction, at the range used in this test
        rng = st.fmean(math.hypot(*p) for r in D['rows'] for p in (r['p0'], r['p1']))
        limit = 0
        for deg in range(1, 61):
            b = math.radians(deg)
            if rng * abs(b - math.atan(math.tan(b) / k_all)) > 0.03:
                break
            limit = deg
        L.append(f"   -> uncorrected, one tag at {rng:.2f} m is off by under 3 cm sideways up to {limit} deg "
                 f"(MAX_TAG_BEARING is {math.degrees(CONFIG_MAX_TAG_BEARING):.0f} deg in config)")
    by_speed = {}
    for k, v in C.items():
        if isinstance(v, dict) and 'scale' in v:
            L.append(f"C  {k:9s} {v['n_fixes']} fixes, DR {v['last_dr']:+.2f} m, at rest: moved {v['scale']*100:.0f}% of what DR claims   "
                     f"lateral {v['lateral_per_m']*100:+.1f} cm/m   yaw: gyro {math.degrees(v['gyro_yaw_per_m']):+.1f} / "
                     f"tag {math.degrees(v['tag_yaw_per_m']):+.1f} deg/m")
            by_speed.setdefault(k.split('_')[1], []).append(v)
        elif isinstance(v, dict) and 'error' in v:
            L.append(f"C  {k:9s} {v['error']}")
    if by_speed:
        L.append("   -> speed map (commanded v -> true / believed distance; the dead reckoning needs this):")
        for sp in sorted(by_speed, key=float):
            vv = by_speed[sp]
            L.append(f"        v={sp}: scale {st.fmean(x['scale'] for x in vv):.2f}   "
                     f"veer {math.degrees(st.fmean(x['gyro_yaw_per_m'] for x in vv)):+.1f} deg/m (gyro)")
        L.append("      if the scale changes with speed, one forward_speed_mps cannot be right; DR needs a speed-dependent gain")
    F = rep.get('F', {})
    if F:
        L.append("F  wheel fit (raw commands; speed = slope * (command - deadzone))")
        for r in F['drive']:
            if 'error' in r:
                L.append(f"     drive {r['dir'] * r['cmd']:+.2f}: {r['error']}")
            else:
                L.append(f"     drive {r['dir'] * r['cmd']:+.2f}: v {r['v']:+.3f} m/s, w {r['omega']:+.3f} rad/s -> "
                         f"left {r['v_left']:+.3f}, right {r['v_right']:+.3f} m/s ({r['n_fixes']} fixes)")
        for r in F['turn']:
            L.append(f"     turn  {r['dir'] * r['cmd']:+.2f}: w {r['omega']:+.3f} rad/s -> wheel {r['wheel_speed']:.3f} m/s")
        if F['stalled_drive'] or F['stalled_turn']:
            L.append(f"     did not move (below the deadzone): drive {F['stalled_drive']}, turn {F['stalled_turn']}")
        for name, key in (('WHEEL_DRIVE_LEFT', 'drive_left'), ('WHEEL_DRIVE_RIGHT', 'drive_right'),
                          ('WHEEL_TURN_LEFT', 'turn_both'), ('WHEEL_TURN_RIGHT', 'turn_both')):
            fit = F[key]
            L.append(f"   -> {name} = ({fit[0]:.3f}, {fit[1]:.3f})" if fit else f"   -> {name}: not enough data to fit")
    L.append('')
    return '\n'.join(L)


def main(args=None):
    # NO: Ctrl+C raises KeyboardInterrupt instead of killing the ROS context, so the
    # motors can still be told to stop in the finally block.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = Calibrator()
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    spin_thread = threading.Thread(target=ex.spin)
    spin_thread.start()
    rep = {}
    try:
        node.get_logger().info('Waiting for IMU...')
        while rclpy.ok() and not node.have_imu:
            node.motor(0.0, 0.0)
            time.sleep(0.05)
        if not node.wait_for_tag():
            print(f'Tag {node.tag_id} was never seen; nothing was moved. Check the camera/apriltag launch and placement.')
            return
        node.stage_a(rep)
        if 'std_x' not in rep.get('A', {}):
            print('Tag not seen enough during stage A; not moving the robot. Re-place it and rerun.')
        else:
            if 'D' in node.stages:
                node.stage_d(rep)   # tag accuracy vs viewing angle
            if 'C' in node.stages:
                node.stage_c(rep)   # straight driving, while the tag is still comfortably ahead
            if 'B' in node.stages:
                node.stage_b(rep)
            if 'F' in node.stages:
                node.stage_f(rep)   # raw-command wheel fit (drives toward/away from the tag)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop(0.5)
        except Exception:
            pass
        text = summarize(rep, node.kin)
        print(text)
        path = f"calibration_{time.strftime('%Y%m%d_%H%M%S')}.json"
        with open(path, 'w') as f:
            json.dump(rep, f, indent=2, default=float)
        print(f'raw results saved to {path}')
        ex.shutdown()
        spin_thread.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()