import math
import time

from waypoint_follower.core import utils, config as cfg
from waypoint_follower.estimation.filter_classes import Measurement, make_estimator

def _speed_gain(speed):
    pts = cfg.SPEED_GAIN
    if speed <= pts[0][0]:
        return pts[0][1]
    for (s0, g0), (s1, g1) in zip(pts, pts[1:]):
        if speed <= s1:
            return g0 + (g1 - g0) * (speed - s0) / (s1 - s0)
    return pts[-1][1]

class Pose:
    """
    The robot's pose. Owns the IMU bookkeeping (timing, stale checks, gyro bias);
    the actual state math (predict / correct) is delegated to self.estimator,
    selected by cfg.ESTIMATOR. x, y, yaw are read and written through it.
    """

    def __init__(self):
        self.estimator = make_estimator()

        self.yaw_rate = 0           # rad/s (interpolate yaw change over time)
        self.gyro_bias = -0.041     # assumed constant bias
        self.last_imu_t = None
        self.have_imu = False

        self.last_raw = None
        self.stale_count = 0
        self.dropped = 0
        self.last_wall = time.time()

        self.calib_samples = None
        self.last_visual_pose = None
        self.last_vis = None        # latest raw tag measurement, for CSV logging

    # x, y, yaw live in the estimator
    @property
    def x(self):
        return self.estimator.x

    @x.setter
    def x(self, value):
        self.estimator.x = value

    @property
    def y(self):
        return self.estimator.y

    @y.setter
    def y(self, value):
        self.estimator.y = value

    @property
    def yaw(self):
        return self.estimator.yaw

    @yaw.setter
    def yaw(self, value):
        self.estimator.yaw = value

    def imu_update(self, raw_deg, timestamp):
        if self.calib_samples is not None:
            self.calib_samples.append(raw_deg)

        if self.last_imu_t is None:
            self.last_imu_t = timestamp
            self.have_imu = True
            return

        self.last_wall = time.time()
        dt = timestamp - self.last_imu_t
        self.last_imu_t = timestamp
        if not (0.0 < dt < 0.2):
            self.dropped += 1
            return

        # prevent repeat/duplicate values
        if raw_deg == self.last_raw:
            self.stale_count += 1
        else:
            self.stale_count = 0
            self.last_raw = raw_deg

        if self.stale_count > 10:
            self.yaw_rate = 0.0
            return

        # instead of raw yaw change, convert to yaw rate over time and use that to determine yaw change
        self.yaw_rate = math.radians(raw_deg - self.gyro_bias)
        self.estimator.predict_yaw(self.yaw_rate, dt)

    def update_position(self, v, dt):
        self.estimator.predict_position(v * _speed_gain(abs(v)), dt)

    def start_calibration(self):
        self.calib_samples = []

    def finish_calibration(self, start_yaw):
        samples, self.calib_samples = self.calib_samples, None
        if samples:
            self.gyro_bias = sum(samples) / len(samples)
        self.yaw = start_yaw
        return self.gyro_bias if samples else None

    def fuse_tags(self, tag_localizer, logger):
        """
        give latest tag measurement to estimator
        return true if a new fix was accepted.
        """

        result = tag_localizer.measure_pose(self.yaw)
        self.last_vis = result # for CSV logging; None if no usable tag
        if result is None or not tag_localizer.fresh:
            return False

        if abs(self.yaw_rate) > cfg.MAX_TURN_RATE_FOR_TAG:
            return False

        x_vis, y_vis, yaw_vis, _ = result
        ids, rng = tag_localizer.last_ids, tag_localizer.last_range

        # convert result to estimator measurement
        m = Measurement(x_vis, y_vis, yaw_vis, range=rng, tag_id=ids[0])
        # get correction
        c = self.estimator.correct(m)

        if c.status == "rejected":
            logger.warn(
                f'Rejecting visual outlier: tags={ids}, rng={rng:.2f}, '
                f'pos_jump={c.pos_jump:.2f}, yaw_jump={c.yaw_jump:.2f}, '
                f'vis=({x_vis:.2f},{y_vis:.2f},{yaw_vis:.2f}), '
                f'pose=({self.x:.2f},{self.y:.2f},{self.yaw:.2f})')
            return False
        if c.status == "forced":
            logger.warn('Two consecutive vision fixes agree but differ from pose; trusting vision.')

        self.last_visual_pose = (x_vis, y_vis, yaw_vis)
        logger.info(
            f'VISION ids={ids}, rng={rng:.2f}, vis=({x_vis:.2f}, {y_vis:.2f}, {yaw_vis:.2f}), '
            f'fused=({self.x:.2f}, {self.y:.2f}, {self.yaw:.2f})')
        
        return True