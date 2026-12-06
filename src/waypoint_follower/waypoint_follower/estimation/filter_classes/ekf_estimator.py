import numpy as np

from waypoint_follower.core import utils, config as cfg, world_map as wm
from waypoint_follower.estimation.filters import Estimator, Measurement, Correction

from filterpy.kalman import ExtendedKalmanFilter


class _MotionEKF(ExtendedKalmanFilter):
    # override predict_x so the motion model f can be set before each predict()

    def __init__(self, dim_x, dim_z):
        super().__init__(dim_x, dim_z)
        self.f = lambda x: x

    def predict_x(self, u=0):
        self.x = self.f(self.x)


class EKFEstimator(Estimator):
    """
    Extended Kalman Filter over s = [x, y, yaw] with covariance P.

    predict_*: propagate s and grow P (needs F, Q)
    correct:   fold in a tag Measurement (needs H, R, S, K), gate, shrink P
    """

    def __init__(self):
        self.ekf = _MotionEKF(dim_x=3, dim_z=2)
        self.ekf.x = np.zeros((3, 1))                   # [x, y, yaw]
        self.ekf.P = np.diag([cfg.EKF_P0_POS ** 2,      # initial variances
                              cfg.EKF_P0_POS ** 2,
                              cfg.EKF_P0_YAW ** 2])
        self.noise_scale = 1.0      # multiplies tag std devs in R (> 1 while moving)

    # Pose / controllers read and write these like plain attributes.
    @property
    def x(self): return self.ekf.x[0, 0]
    @x.setter
    def x(self, v): self.ekf.x[0, 0] = v

    @property
    def y(self): return self.ekf.x[1, 0]
    @y.setter
    def y(self, v): self.ekf.x[1, 0] = v

    @property
    def yaw(self): return self.ekf.x[2, 0]
    @yaw.setter
    def yaw(self, v): self.ekf.x[2, 0] = v

    # gyro is around 25 hz
    def predict_yaw(self, rate, dt):
        # s update (update after 1 gyro step)
        # only yaw changes; it's a gyro step
        def f(x):
            x = x.copy()
            x[2, 0] = utils.wrap_to_pi(x[2, 0] + rate * dt)
            return x
            
        # F (jacobian, how much new state changes if current state is believed)
        # new yaw = old yaw + (constant), d(new_yaw)/d(old_yaw) = 1.
        # x and y are unchanged, so jacobian is just identity
        # so just identity
        F = np.eye(3)

        # Q (noise covariance)
        # EKF_Q_YAW is a std dev per sqrt(second) for gyro uncertainty
        # variance per dt step is thus var**2 * d
        # plus a turning term: gyro scale / skid error grows with the angle turned this step
        # (EKF_Q_YAW_PER_RAD = fraction of each turn that may be wrong)
        turned = abs(rate) * dt
        # Q = np.diag([0.0, 0.0, cfg.EKF_Q_YAW ** 2 * dt + (cfg.EKF_Q_YAW_PER_RAD * turned) ** 2])
        Q = np.diag([0.0, 0.0, cfg.EKF_Q_YAW ** 2 * dt + cfg.EKF_Q_YAW_PER_RAD ** 2 * turned])

        # Pred = FPF^T + Q
        self.ekf.f, self.ekf.F, self.ekf.Q = f, F, Q
        self.ekf.predict()

    # position is around 50 hz
    def predict_position(self, v, dt):
        # s update (uses current yaw)
        yaw = self.ekf.x[2, 0]
        x_delta = v * np.cos(yaw) * dt
        y_delta = v * np.sin(yaw) * dt

        def f(x):
            x = x.copy()
            x[0, 0] += x_delta
            x[1, 0] += y_delta
            return x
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
        self.ekf.f, self.ekf.F, self.ekf.Q = f, F, Q
        self.ekf.predict()


    def correct(self, m: Measurement) -> Correction:
        z = np.array([[m.x], [m.y]])
        R = self._measurement_noise(m.range)

        # H (sensor state, should just reflect x, y, yaw)
        H = np.eye(3)[:2]

        # nu (distance between tag reading and expected loc)
        nu = z - H @ self.ekf.x
        # nu[2] = utils.wrap_to_pi(nu[2]) 

        pos_jump = float(np.hypot(nu[0, 0], nu[1, 0]))
        # yaw_jump = float(abs(nu[2]))
        yaw_jump = float(abs(utils.wrap_to_pi(m.yaw - self.ekf.x[2, 0])))

        # S (how big of an error do we expect given expected noise and uncertainty)
        S = H @ self.ekf.P @ H.T + R

        # mahalonobis gate (error in expected errors)
        # consistency of tag
        d2 = (nu.T @ np.linalg.solve(S, nu)).item()
        if d2 > cfg.EKF_GATE: # if incosistent, reject
            return Correction("rejected", pos_jump, yaw_jump)
        
        # K (gain, how much we trust error)
        # big P -> large cov, unsure
        # small R -> good tag
        # s (update state)
        # P (update uncertainty (should decrease since we got more info))
        # FilterPy does K, x and P (Joseph form)
        self.ekf.update(z, lambda x: H, lambda x: H @ x, R=R)
        self.ekf.x[2, 0] = utils.wrap_to_pi(self.ekf.x[2, 0])

        return Correction("fused", pos_jump, yaw_jump)

    def _measurement_noise(self, rng, bearing=0.0):
        # R for a tag at distance rng (m) and bearing (rad, left +).
        # Range error lies along the line of sight, bearing error across it;
        # rotate that ellipse into the robot's [forward, left] frame.
        sigma_along = (cfg.EKF_R_RANGE_BASE + cfg.EKF_R_RANGE_PER_M * rng) * self.noise_scale
        sigma_across = (cfg.EKF_R_POS_BASE + rng * cfg.EKF_R_BEARING) * self.noise_scale
        c, s = np.cos(bearing), np.sin(bearing)
        rot = np.array([[c, -s], [s, c]])
        return rot @ np.diag([sigma_along ** 2, sigma_across ** 2]) @ rot.T

    def _hx(self, x, tag_xy):
        # where the known tag should appear in the robot frame: [forward, left]
        c, s = np.cos(x[2, 0]), np.sin(x[2, 0])
        dx, dy = tag_xy[0] - x[0, 0], tag_xy[1] - x[1, 0]
        return np.array([[ c * dx + s * dy],
                         [-s * dx + c * dy]])

    def _H(self, x, tag_xy):
        # Jacobian of _hx w.r.t. [x, y, yaw]
        fwd, left = self._hx(x, tag_xy)[:, 0]
        c, s = np.cos(x[2, 0]), np.sin(x[2, 0])
        return np.array([[-c, -s,  left],
                         [ s, -c, -fwd]])

    def observe(self, tag_id, z, R):
        # z: tag position relative to the robot centre, shape (2, 1): [forward, left] (m)
        if tag_id not in wm.TAGS:
            return Correction("waiting", 0.0, 0.0)      # not a tag on our map
        tag_xy = wm.TAGS[tag_id]

        H = self._H(self.ekf.x, tag_xy)
        nu = z - self._hx(self.ekf.x, tag_xy)
        S = H @ self.ekf.P @ H.T + R

        pos_jump = float(np.hypot(nu[0, 0], nu[1, 0]))

        # Mahalanobis gate
        d2 = (nu.T @ np.linalg.solve(S, nu)).item()
        if d2 > cfg.EKF_GATE:
            return Correction("rejected", pos_jump, 0.0)

        self.ekf.update(z, self._H, self._hx, R=R, args=(tag_xy,), hx_args=(tag_xy,))
        self.ekf.x[2, 0] = utils.wrap_to_pi(self.ekf.x[2, 0])
        return Correction("fused", pos_jump, 0.0)

    @property
    def pos_std(self):
        """Position uncertainty (m), for the later 'lost, go search' trigger."""
        return float(np.sqrt(max(self.ekf.P[0, 0] + self.ekf.P[1, 1], 0.0)))