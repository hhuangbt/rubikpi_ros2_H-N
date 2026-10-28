import math
from waypoint_follower.core import utils
import time

from waypoint_follower.core import config as cfg

class Pose:
    def __init__(self):
        self.yaw = 0                # rad (heading = 0 by default)
        self.yaw_rate = 0           # rad/s (interpolate yaw change over time)
        self.gyro_bias = -0.041     # assumed constant bias

        self.last_imu_t = None
        self.have_imu = False
        self.x = 0
        self.y = 0

        self.last_raw = None
        self.stale_count = 0
        self.dropped = 0
        self.last_wall = time.time()

        self.calib_samples = None
        self.pending_vision = None
        self.last_visual_pose = None
        self.last_vis = None        # latest raw tag measurement, for CSV logging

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
        self.yaw = utils.wrap_to_pi(self.yaw + self.yaw_rate * dt)

    def visual_update(self, x_vis, y_vis, yaw_vis, alpha_pos=0.9, alpha_yaw=0.25):
        """
        Fuse visual pose estimate into current dead-reckoning pose.

        alpha close to 1.0 trusts vision more.
        alpha close to 0.0 trusts dead reckoning/IMU more.
        """
        self.x = (1.0 - alpha_pos) * self.x + alpha_pos * x_vis
        self.y = (1.0 - alpha_pos) * self.y + alpha_pos * y_vis

        yaw_error = utils.wrap_to_pi(yaw_vis - self.yaw)
        self.yaw = utils.wrap_to_pi(self.yaw + alpha_yaw * yaw_error)

    # don't really have any true position measurement
    # so just using dead reckoning based on heading and velocity
    def update_position(self, v, dt):
        self.x += v * math.cos(self.yaw) * dt
        self.y += v * math.sin(self.yaw) * dt

    def start_calibration(self):
        self.calib_samples = []

    def finish_calibration(self, start_yaw):
        samples, self.calib_samples = self.calib_samples, None
        if samples:
            self.gyro_bias = sum(samples) / len(samples)
        self.yaw = start_yaw
        return self.gyro_bias if samples else None

    def update_from_tags(self, tag_localizer, logger):
        """
        Pull the latest tag measurement and fuse it into this pose.
        Returns True only if a new fix was blended in.
        """
        result = tag_localizer.estimate_robot_pose()
        self.last_vis = result            # for CSV logging; None if no usable tag
        if result is None or not tag_localizer.fresh:
            return False

        x_vis, y_vis, yaw_vis, _ = result
        ids, rng = tag_localizer.last_ids, tag_localizer.last_range
        pos_jump = math.hypot(x_vis - self.x, y_vis - self.y)
        yaw_jump = abs(utils.wrap_to_pi(yaw_vis - self.yaw))

        # large disagreement
        if pos_jump > cfg.MAX_VISUAL_POSITION_JUMP or yaw_jump > cfg.MAX_VISUAL_YAW_JUMP:
            prev = self.pending_vision
            self.pending_vision = (x_vis, y_vis, yaw_vis)
            # if agrees twice in a row, then can use
            agrees = (prev is not None
                    and math.hypot(x_vis - prev[0], y_vis - prev[1]) < cfg.AGREE_POS
                    and abs(utils.wrap_to_pi(yaw_vis - prev[2])) < cfg.AGREE_YAW)
            if not agrees:
                logger.warn(
                    f'Rejecting visual outlier: tags={ids}, rng={rng:.2f}, '
                    f'pos_jump={pos_jump:.2f}, yaw_jump={yaw_jump:.2f}, '
                    f'vis=({x_vis:.2f},{y_vis:.2f},{yaw_vis:.2f}), '
                    f'pose=({self.x:.2f},{self.y:.2f},{self.yaw:.2f})')
                return False
            logger.warn('Two consecutive vision fixes agree but differ from pose; trusting vision.')
        self.pending_vision = None

        close = rng is not None and rng < cfg.CLOSE_RANGE
        self.visual_update(
            x_vis, y_vis, yaw_vis,
            alpha_pos=cfg.ALPHA_POS_CLOSE if close else cfg.ALPHA_POS_FAR,
            alpha_yaw=cfg.ALPHA_YAW_CLOSE if close else cfg.ALPHA_YAW_FAR,
        )
        self.last_visual_pose = (x_vis, y_vis, yaw_vis)
        logger.info(
            f'VISION ids={ids}, rng={rng:.2f}, vis=({x_vis:.2f}, {y_vis:.2f}, {yaw_vis:.2f}), '
            f'fused=({self.x:.2f}, {self.y:.2f}, {self.yaw:.2f})')
        return True