import math
from waypoint_follower import utils
import rclpy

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
        self.dropped = 0
        self.last_wall = rclpy.time.time() # type: ignore

    def imu_update(self, raw_deg, timestamp):
        if self.last_imu_t is None:
            self.last_imu_t = timestamp
            self.have_imu = True
            return

        self.last_wall = rclpy.time.time() # type: ignore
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

    #Added for Homework 2
    def visual_update(self, x_vis, y_vis, yaw_vis, alpha_pos=0.4, alpha_yaw=0.25):
        """
        Fuse visual pose estimate into current dead-reckoning pose.

        alpha close to 1.0 trusts vision more.
        alpha close to 0.0 trusts odometry/IMU more.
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

