import math
import time

from waypoint_follower.core import utils, config as cfg
from waypoint_follower.estimation.filters import make_estimator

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
    robot pose
    contains IMU bookkeeping,
    the actual state math is in estimator/filters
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
        # self.last_visual_pose = None
        self.rejected_in_a_row = 0      # consecutive large-jump rejections; reset by any fused tag
        self.moving = False             # True while driving a hop; rejections then don't count toward lost

    # x, y, yaw live in the estimator
    @property
    def x(self): return self.estimator.x
    @x.setter
    def x(self, value): self.estimator.x = value

    @property
    def y(self): return self.estimator.y
    @y.setter
    def y(self, value): self.estimator.y = value

    @property
    def yaw(self): return self.estimator.yaw
    @yaw.setter
    def yaw(self, value): self.estimator.yaw = value

    @property
    def lost(self):
        """Tags keep disagreeing with the pose by a lot: the estimate has drifted, re-localize."""
        return self.rejected_in_a_row >= cfg.LOST_REJECTS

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
        give every newly seen tag to the estimator
        return true if at least one tag was used.
        """

        observations = tag_localizer.measure_tags()
        self.last_vis = None # for CSV logging; (nan, nan, nan, n) when tags were used
        if not observations:
            return False

        if abs(self.yaw_rate) > cfg.MAX_TURN_RATE_FOR_TAG:
            return False

        used = 0
        for obs in observations:
            R = self.estimator._measurement_noise(obs.range, obs.bearing) # type: ignore
            c = self.estimator.observe(obs.tag_id, obs.z, R)

            if c.status == "rejected":
                # a big disagreement counts toward being lost; small ones are just noisy sightings
                if c.pos_jump > cfg.LOST_JUMP and not self.moving:
                    self.rejected_in_a_row += 1
                logger.warn(
                    f'Rejecting tag {obs.tag_id}: rng={obs.range:.2f}, '
                    f'brg={math.degrees(obs.bearing):+.0f}, jump={c.pos_jump:.2f}, '
                    f'z=({obs.z[0, 0]:.2f},{obs.z[1, 0]:.2f}), '
                    f'pose=({self.x:.2f},{self.y:.2f},{self.yaw:.2f}), '
                    f'rejected in a row={self.rejected_in_a_row}')
                continue

            if c.status == "fused":
                self.rejected_in_a_row = 0

            used += 1
            logger.info(
                f'TAG {c.status} id={obs.tag_id}, rng={obs.range:.2f}, '
                f'brg={math.degrees(obs.bearing):+.0f}, z=({obs.z[0, 0]:.2f}, {obs.z[1, 0]:.2f}), '
                f'pose=({self.x:.2f}, {self.y:.2f}, {self.yaw:.2f})')

        return used > 0