import math
from waypoint_follower import utils

class Pose:
    def __init__(self):
        self.yaw = 0 # rad (heading = 0 by default)
        self.yaw_rate = 0 # rad/s (interpolate yaw change over time)
        self.gyro_bias = -0.041      # assumed constant bias
        self.last_imu_t = None
        self.have_imu = False
        self.x = 0
        self.y = 0

        self.last_raw = None
        self.stale_count = 0

    def imu_update(self, raw_deg, timestamp):
        if self.last_imu_t is None:
            self.last_imu_t = timestamp
            self.have_imu = True
            return

        dt = timestamp - self.last_imu_t
        self.last_imu_t = timestamp
        if not (0.0 < dt < 0.2):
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

    # don't really have any true position measurement
    # so just using dead reckoning based on heading and velocity
    def update_position(self, v, dt):
        self.x += v * math.cos(self.yaw) * dt
        self.y += v * math.sin(self.yaw) * dt

