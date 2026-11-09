import math

from waypoint_follower.core import utils, config as cfg
from waypoint_follower.estimation.filters import Estimator, Measurement, Correction


class CurrentEstimator(Estimator):
    """
    blend of dead reckoning and vision, with an outlier gate.
    """

    def __init__(self):
        super().__init__()
        self.pending_vision = None

    def predict_yaw(self, rate, dt):
        self.yaw = utils.wrap_to_pi(self.yaw + rate * dt)

    # don't really have any true position measurement
    # so just using dead reckoning based on heading and velocity
    def predict_position(self, v, dt):
        self.x += v * math.cos(self.yaw) * dt
        self.y += v * math.sin(self.yaw) * dt

    def correct(self, m: Measurement) -> Correction:
        pos_jump = math.hypot(m.x - self.x, m.y - self.y)
        yaw_jump = abs(utils.wrap_to_pi(m.yaw - self.yaw))
        status = "fused"

        # pos_jump is too large, hold until pos agrees twice in a row
        if pos_jump > cfg.MAX_VISUAL_POSITION_JUMP or yaw_jump > cfg.MAX_VISUAL_YAW_JUMP:
            prev = self.pending_vision
            self.pending_vision = (m.x, m.y, m.yaw)
            agrees = (prev is not None
                      and math.hypot(m.x - prev[0], m.y - prev[1]) < cfg.AGREE_POS
                      and abs(utils.wrap_to_pi(m.yaw - prev[2])) < cfg.AGREE_YAW)
            if not agrees:
                return Correction("rejected", pos_jump, yaw_jump)
            status = "forced"
        self.pending_vision = None

        close = m.range is not None and m.range < cfg.CLOSE_RANGE
        self._blend(
            m.x, m.y, m.yaw,
            alpha_pos=cfg.ALPHA_POS_CLOSE if close else cfg.ALPHA_POS_FAR,
            alpha_yaw=cfg.ALPHA_YAW_CLOSE if close else cfg.ALPHA_YAW_FAR,
        )
        return Correction(status, pos_jump, yaw_jump)

    def _blend(self, x_vis, y_vis, yaw_vis, alpha_pos, alpha_yaw):
        """
        Fuse visual pose estimate into current dead-reckoning pose.

        alpha close to 1.0 trusts vision more.
        alpha close to 0.0 trusts dead reckoning/IMU more.
        """
        self.x = (1.0 - alpha_pos) * self.x + alpha_pos * x_vis
        self.y = (1.0 - alpha_pos) * self.y + alpha_pos * y_vis

        yaw_error = utils.wrap_to_pi(yaw_vis - self.yaw)
        self.yaw = utils.wrap_to_pi(self.yaw + alpha_yaw * yaw_error)