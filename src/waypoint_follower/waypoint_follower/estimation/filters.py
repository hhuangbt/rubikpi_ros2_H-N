"""
Estimator for pose
from x, y, yaw
  predict:  advance the state from gyro / commanded speed
  correct:  correct based on april tag measurement
"""
import math
import numpy as np
from dataclasses import dataclass

from waypoint_follower.core import utils, config as cfg


@dataclass
class Measurement:
    x: float
    y: float
    yaw: float
    range: float                # m, distance to the tag
    tag_id: int
    stamp: float | None = None  # s, detection time


@dataclass
class Correction:
    # how the estimator predicts change should go
    status: str     # fused, forced, rejected
    pos_jump: float # m, distance between measurement and new estimate
    yaw_jump: float # rad, heading difference between measurement and new estimate


class Estimator:
    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

    def predict_yaw(self, rate, dt):
        # turn by rad/s over dt sec
        raise NotImplementedError

    def predict_position(self, v, dt):
        # move to x,y by speed v over dt sec
        raise NotImplementedError

    def correct(self, m: Measurement) -> Correction:
        # correct if apriltag given measurement
        raise NotImplementedError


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


class EKFEstimator(Estimator):
    """
    Extended Kalman Filter over s = [x, y, yaw] with covariance P.

    predict_*: propagate s and grow P (needs F, Q)
    correct:   fold in a tag Measurement (needs H, R, S, K), gate, shrink P
    """

    def __init__(self):
        self.s = np.zeros(3)                        # [x, y, yaw]
        self.P = np.diag([cfg.EKF_P0_POS ** 2,      # initial variances
                          cfg.EKF_P0_POS ** 2,
                          cfg.EKF_P0_YAW ** 2])

    # Pose / controllers read and write these like plain attributes.
    @property
    def x(self): 
        return self.s[0]
    
    @x.setter
    def x(self, v): 
        self.s[0] = v

    @property
    def y(self): 
        return self.s[1]
    
    @y.setter
    def y(self, v): 
        self.s[1] = v

    @property
    def yaw(self): return self.s[2]
    @yaw.setter
    def yaw(self, v): self.s[2] = v

    # gyro is around 25 hz
    def predict_yaw(self, rate, dt):
        # s update
        # F 
        # Q
        # P = F P F^T + Q
        raise NotImplementedError

    # position is around 50 hz
    def predict_position(self, v, dt):
        # s update (uses current yaw)
        # F = Jacobian of the motion model w.r.t. [x, y, yaw]
        # Q for this step (speed error; scales with dt)
        # P = F P F^T + Q
        raise NotImplementedError

    def correct(self, m: Measurement) -> Correction:
        z = np.array([m.x, m.y, m.yaw])
        R = self._measurement_noise(m.range)

        # H
        # innovation nu = z - H s          (wrap the yaw component!)
        # S = H P H^T + R
        # gate: nu^T S^-1 nu  vs  cfg.EKF_GATE   -> return rejected if over
        # K = P H^T S^-1
        # s = s + K nu                     (wrap yaw)
        # P = (I - K H) P                  (keep it symmetric)

        pos_jump = 0.0
        yaw_jump = 0.0
        return Correction("fused", pos_jump, yaw_jump)

    def _measurement_noise(self, rng):
        # R for a tag at distance rng (m)
        sigma_pos = cfg.EKF_R_POS_BASE + cfg.EKF_R_POS_PER_M * rng # (and yaw)
        # return np.diag([...])
        raise NotImplementedError

    @property
    def pos_std(self):
        """Position uncertainty (m), for the later 'lost, go search' trigger."""
        return float(np.sqrt(max(self.P[0, 0] + self.P[1, 1], 0.0)))

ESTIMATORS = {
    "current": CurrentEstimator,
    "ekf": EKFEstimator,
}

def make_estimator(name=None) -> Estimator:
    name = cfg.ESTIMATOR if name is None else name
    if name not in ESTIMATORS:
        raise ValueError(f"Unknown estimator '{name}'. Options: {sorted(ESTIMATORS)}")
    return ESTIMATORS[name]()