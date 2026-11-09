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

from filterpy.kalman import ExtendedKalmanFilter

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
    def yaw(self): 
        return self.s[2]
    
    @yaw.setter
    def yaw(self, v): 
        self.s[2] = v

    # gyro is around 25 hz
    def predict_yaw(self, rate, dt):
        # s update (update after 1 gyro step)
        # only yaw changes; it's a gyro step
        self.s[2] = utils.wrap_to_pi(self.s[2] + rate * dt)
            
        # F (jacobian, how much new state changes if current state is believed)
        # new yaw = old yaw + (constant), d(new_yaw)/d(old_yaw) = 1.
        # x and y are unchanged, so jacobian is just identity
        # so just identity
        F = np.eye(3)

        # Q (noise covariance)
        # EKF_Q_YAW is a std dev per sqrt(second) for gyro uncertainty
        # variance per dt step is thus var**2 * d
        Q = np.diag([0.0, 0.0, cfg.EKF_Q_YAW ** 2 * dt])

        # Pred = FPF^T + Q
        self.P = F @ self.P @ F.T + Q

    # position is around 50 hz
    def predict_position(self, v, dt):
        # s update (uses current yaw)
        yaw = self.s[2]
        x_delta = v * np.cos(yaw) * dt
        y_delta = v * np.sin(yaw) * dt

        self.s[0] = self.s[0] + x_delta
        self.s[1] = self.s[1] + y_delta
        # self.s[2] = yaw

        # F = Jacobian of the motion model w.r.t. [x, y, yaw]
        # d(x + vel*cos(yaw)*dt) / dx = 1
        # d(x + vel*cos(yaw)*dt) / dy = 0
        # d(x + vel*cos(yaw)*dt) / dyaw = −v*sin(yaw)*dt

        # d(y + vel*sin(yaw)*dt) / dx = 0
        # d(y + vel*sin(yaw)*dt) / dy = 1
        # d(y + vel*sin(yaw)*dt) / dyaw = v*cost(yaw)*dt

        # dyaw / dx = 0
        # dyaw / dy = 0
        # dyaw / dyaw = 1
        F = np.array([
            [1, 0, -1 * y_delta],
            [0, 1, x_delta],
            [0, 0, 1]
        ])

        # Q for this step (speed error; scales with dt)
        q2dt = cfg.EKF_Q_POS ** 2 * dt

        # assume equal noise in x and y, none in yaw
        # Q = np.diag([q2dt, q2dt, 0.0])

        # direction-aware
        # noise only along the heading (cos yaw, sin yaw)
        u = np.array([np.cos(yaw), np.sin(yaw)])
        Q = np.zeros((3, 3))
        Q[:2, :2] = q2dt * np.outer(u, u)

        # Pred = FPF^T + Q
        self.P = F @ self.P @ F.T + Q


    def correct(self, m: Measurement) -> Correction:
        z = np.array([m.x, m.y])
        R = self._measurement_noise(m.range)

        # H (sensor state, should just reflect x, y, yaw)
        H = np.eye(3)[:2]

        # nu (distance between tag reading and expected loc)
        nu = z - H @ self.s
        # nu[2] = utils.wrap_to_pi(nu[2]) 

        pos_jump = float(np.hypot(nu[0], nu[1]))
        # yaw_jump = float(abs(nu[2]))
        yaw_jump = float(abs(utils.wrap_to_pi(m.yaw - self.s[2])))

        # S (how big of an error do we expect given expected noise and uncertainty)
        S = H @ self.P @ H.T + R

        # mahalonobis gate (error in expected errors)
        # consistency of tag
        d2 = float(nu @ np.linalg.solve(S, nu))
        if d2 > cfg.EKF_GATE: # if incosistent, reject
            return Correction("rejected", pos_jump, yaw_jump)
        
        # K (gain, how much we trust error)
        # big P -> large cov, unsure
        # small R -> good tag
        K = self.P @ H.T @ np.linalg.inv(S)

        # s (update state)
        self.s = self.s + K @ nu
        self.s[2] = utils.wrap_to_pi(self.s[2])

        # P (update uncertainty (should decrease since we got more info))
        self.P = (np.eye(3) - K @ H) @ self.P
        self.P = 0.5 * (self.P + self.P.T) # symmetrize

        return Correction("fused", pos_jump, yaw_jump)

    def _measurement_noise(self, rng):
        # R for a tag at distance rng (m)
        sigma_pos = cfg.EKF_R_POS_BASE + cfg.EKF_R_POS_PER_M * rng
        sigma_yaw = cfg.EKF_R_YAW_BASE + cfg.EKF_R_YAW_PER_M * rng
        # return np.diag([sigma_pos ** 2, sigma_pos ** 2, sigma_yaw ** 2])
        return np.diag([sigma_pos ** 2, sigma_pos ** 2])

    @property
    def pos_std(self):
        """Position uncertainty (m), for the later 'lost, go search' trigger."""
        return float(np.sqrt(max(self.P[0, 0] + self.P[1, 1], 0.0)))

class EKFSlam(Estimator):
    """
    Extended Kalman Filter w SLAM
    """

    def __init__(self):
        # just reassign to larger np arr when we get more landmarks?
        self.s = np.zeros(3)                        # [x, y, yaw]
        self.P = np.diag([cfg.EKF_P0_POS ** 2,      # initial variances
                          cfg.EKF_P0_POS ** 2,
                          cfg.EKF_P0_YAW ** 2])

    @property
    def x(self): return self.s[0]
    @x.setter
    def x(self, v): self.s[0] = v
    
    @property
    def y(self): return self.s[1]
    @y.setter
    def y(self, v): self.s[1] = v
    
    @property
    def yaw(self): return self.s[2]
    @yaw.setter
    def yaw(self, v): self.s[2] = v

    # gyro is around 25 hz
    def predict_yaw(self, rate, dt):
        

    # position is around 50 hz
    def predict_position(self, v, dt):
        
    def correct(self, m: Measurement) -> Correction:

    def observe(tag_id, z, R):
        

    def _measurement_noise(self, rng):
        # R for a tag at distance rng (m)
        sigma_pos = cfg.EKF_R_POS_BASE + cfg.EKF_R_POS_PER_M * rng
        sigma_yaw = cfg.EKF_R_YAW_BASE + cfg.EKF_R_YAW_PER_M * rng
        # return np.diag([sigma_pos ** 2, sigma_pos ** 2, sigma_yaw ** 2])
        return np.diag([sigma_pos ** 2, sigma_pos ** 2])

    @property
    def pos_std(self):
        """Position uncertainty (m), for the later 'lost, go search' trigger."""
        return float(np.sqrt(max(self.P[0, 0] + self.P[1, 1], 0.0)))


ESTIMATORS = {
    "current": CurrentEstimator,
    "ekf": EKFEstimator,
    "ekfslam": EKFSlam,
}

def make_estimator(name=None) -> Estimator:
    name = cfg.ESTIMATOR if name is None else name
    if name not in ESTIMATORS:
        raise ValueError(f"Unknown estimator '{name}'. Options: {sorted(ESTIMATORS)}")
    return ESTIMATORS[name]()