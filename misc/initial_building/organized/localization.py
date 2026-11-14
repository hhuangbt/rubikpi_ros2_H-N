import math
import z_initial_testing.organized.utils as utils

class Pose:
    def __init__(self):
        self.yaw = 0 # rad (heading = 0 by default)
        self.yaw_rate = 0 # rad/s (interpolate yaw change over time)
        self.gyro_bias = -0.36      # assumed constant bias
        self.last_imu_t = None
        self.have_imu = False
        self.x = 0
        self.y = 0

    def imu_update(self, raw_deg, timestamp):
        # raw = yaw_from_quaternion(msg.orientation)
        # use raw gyro since appears to be more accurate
        # raw = msg.angular_velocity.z # in deg/s so no yaw_from_quaternion
        # t = msg.header.stamp.sec + (msg.header.stamp.nanosec * 1e-9)

        if self.last_imu_t is None: 
            self.last_imu_t = timestamp
            self.have_imu = True
            return

        dt = timestamp - self.last_imu_t
        self.last_imu_t = timestamp
        if not (0.0 < dt < 0.2):
            return

        # instead of raw yaw change, convert to yaw rate over time and use that to determine yaw change
        self.yaw_rate = math.radians(raw_deg - self.gyro_bias)
        self.yaw = utils.wrap_to_pi(self.yaw + self.yaw_rate * dt)

    # don't really have any true position measurement
    # so just using dead reckoning based on heading and velocity
    def update_position(self, v, dt):
        self.x += v * math.cos(self.yaw) * dt
        self.y += v * math.sin(self.yaw) * dt

