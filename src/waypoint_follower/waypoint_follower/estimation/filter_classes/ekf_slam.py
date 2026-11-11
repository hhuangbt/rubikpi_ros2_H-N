import numpy as np

from waypoint_follower.core import utils, config as cfg
from waypoint_follower.estimation.filters import Estimator, Measurement, Correction

from filterpy.kalman import ExtendedKalmanFilter


def jacobian(f, x, eps=1e-6):
    # jacobian of f at x
    x = np.asarray(x, float)
    cols = []
    for j in range(x.shape[0]):
        dx = np.zeros_like(x)
        dx[j, 0] = eps
        cols.append((f(x + dx) - f(x - dx)) / (2 * eps))
    return np.hstack(cols)


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


class _MotionEKF(ExtendedKalmanFilter):
    #override predict_x since we need to use heading

    def __init__(self, dim_x, dim_z):
        super().__init__(dim_x, dim_z)
        # motion model, set before each predict()
        self.f = lambda x: x

    def predict_x(self, u=0):
        self.x = self.f(self.x)

class EKFSlam(Estimator):
    """
    Extended Kalman Filter w SLAM
    """

    def __init__(self):
        # set of landmarks we've seen so far + locs
        self.landmarks = {}
        
        # x = 3 (state size), z = 2 (updates from landmark size)
        self.ekf = _MotionEKF(dim_x=3, dim_z=2)

        # just reassign to larger np arr when we get more landmarks?
        self.ekf.x = np.zeros((3, 1))                   # [x, y, yaw]
        self.ekf.P = np.diag([cfg.EKF_P0_POS ** 2,      # initial variances
                              cfg.EKF_P0_POS ** 2,
                              cfg.EKF_P0_YAW ** 2])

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
        n = self.ekf.dim_x

        # yaw turns by rate*dt
        def f(x): 
            x = x.copy()
            x[2, 0] = utils.wrap_to_pi(x[2, 0] + rate * dt)
            return x

        # use new update func
        self.ekf.f = f 
        # Jacobian of f
        self.ekf.F = np.eye(n)

        self.ekf.Q = np.zeros((n, n))
        self.ekf.Q[2, 2] = cfg.EKF_Q_YAW ** 2 * dt  # gyro noise

        # turning in place shifts the robot centre a bit
        self.ekf.Q[0, 0] = self.ekf.Q[1, 1] = cfg.EKF_Q_TURN ** 2 * abs(rate) * dt

        # x = f(x), P = F P F^T + Q
        self.ekf.predict()  

    # position is around 50 hz
    def predict_position(self, v, dt):
        n = self.ekf.dim_x
        yaw = self.ekf.x[2, 0]
        x_delta = v * np.cos(yaw) * dt
        y_delta = v * np.sin(yaw) * dt

        # move along the heading
        def f(x): 
            x = x.copy()
            x[0, 0] += x_delta
            x[1, 0] += y_delta
            return x

        F = np.eye(n)
        F[0, 2] = -y_delta
        F[1, 2] = x_delta

        u = np.array([np.cos(yaw), np.sin(yaw)])
        w = np.array([-np.sin(yaw), np.cos(yaw)])       # sideways
        dist = abs(v) * dt                              # m driven this step (0 when stopped)
        Q = np.zeros((n, n))
        Q[:2, :2] = (cfg.EKF_Q_ALONG ** 2 * dist * np.outer(u, u) +     # speed / start-stop error 
                     cfg.EKF_Q_ACROSS ** 2 * dist * np.outer(w, w))     # sideways slip

        self.ekf.f, self.ekf.F, self.ekf.Q = f, F, Q
        self.ekf.predict()
        
    # def correct(self, m: Measurement) -> Correction:

    def observe(self, tag_id, z, R):
        # z: tag position relative to the robot centre, shape (2, 1): [forward, left] (m)
        # R: 2x2 measurement noise for this sighting

        # 1. first time we see this tag: add it to the state, nothing to correct yet.
        #    Only from a close, central sighting: a bad first estimate is never fixed later,
        #    because better sightings then look like outliers to the gate.
        if tag_id not in self.landmarks:
            fwd, left = z[0, 0], z[1, 0]
            if np.hypot(fwd, left) > cfg.NEW_TAG_MAX_RANGE or abs(np.arctan2(left, fwd)) > cfg.NEW_TAG_MAX_BEARING:
                return Correction("waiting", 0.0, 0.0)      # wait for a better view
            self._add_landmark(tag_id, z, R)
            return Correction("added", 0.0, 0.0)

        # row of landmark in ekf.x
        idx = self.landmarks[tag_id]

        # where the tag appears vs where the state says it should be
        H = self._H(self.ekf.x, idx)        # 2 x n
        nu = z - self._hx(self.ekf.x, idx)  # 2 x 1
        S = H @ self.ekf.P @ H.T + R        # 2 x 2, expected spread of nu

        pos_jump = float(np.hypot(nu[0, 0], nu[1, 0]))

        # 3. Mahalanobis gate: reject sightings far outside what P and R allow
        d2 = (nu.T @ np.linalg.solve(S, nu)).item()
        if d2 > cfg.EKF_GATE: return Correction("rejected", pos_jump, 0.0)

        # 4. FilterPy does K, x and P (Joseph form)
        self.ekf.update(z, self._H, self._hx, R=R, args=(idx,), hx_args=(idx,))
        self.ekf.x[2, 0] = utils.wrap_to_pi(self.ekf.x[2, 0])

        return Correction("fused", pos_jump, 0.0)
        

    def _measurement_noise(self, rng, bearing=0.0):
        # R for a tag at distance rng (m) and bearing (rad, left +).
        # Range error lies along the line of sight, bearing error across it;
        # rotate that ellipse into the robot's [forward, left] frame.
        sigma_along = cfg.EKF_R_RANGE_BASE + cfg.EKF_R_RANGE_PER_M * rng
        sigma_across = cfg.EKF_R_POS_BASE + rng * cfg.EKF_R_BEARING
        c, s = np.cos(bearing), np.sin(bearing)
        rot = np.array([[c, -s], [s, c]])
        return rot @ np.diag([sigma_along ** 2, sigma_across ** 2]) @ rot.T

    @property
    def pos_std(self):
        """Position uncertainty (m), for the later 'lost, go search' trigger."""
        return float(np.sqrt(max(self.ekf.P[0, 0] + self.ekf.P[1, 1], 0.0)))

    def _hx(self, x, idx):
        # translate landmark at row idx to robot frame coords
        robot_xy = x[0:2]
        robot_yaw = x[2, 0]
        tag_xy = x[idx:idx + 2]

        # get displacement of tag to robot in world frame
        offset_world = tag_xy - robot_xy

        # translate world frame displacement to robot frame displacement
        world_to_robot = rot(robot_yaw).T          # rotate by -yaw
        offset_robot = world_to_robot @ offset_world

        # [forward, left]: what the camera should see
        return offset_robot                  

    def _H(self, x, idx):
        # Jacobian of _hx w.r.t. the whole state
        return jacobian(lambda s: self._hx(s, idx), x)
    
    def _add_landmark(self, tag_id, z, R):
        # add a landmark seen at z (robot frame) and grow x and P.
        state, P = self.ekf.x, self.ekf.P
        n = state.shape[0]

        # robot-frame measurement -> world position, given a robot pose (x, y, yaw)
        def tag_in_world(robot_pose, measurement):
            robot_xy = robot_pose[0:2]
            robot_yaw = robot_pose[2, 0]
            return robot_xy + rot(robot_yaw) @ measurement

        robot_pose = state[0:3]
        tag_xy = tag_in_world(robot_pose, z)

        # how much the tag's world position shifts if the robot pose / the measurement is a bit off
        d_tag_d_robot = jacobian(lambda pose: tag_in_world(pose, z), robot_pose)    # 2 x 3
        d_tag_d_meas = jacobian(lambda meas: tag_in_world(robot_pose, meas), z)     # 2 x 2

        P_robot = P[0:3, 0:3]
        P_robot_vs_all = P[0:3, :]

        # new tag is uncertain because the robot pose was uncertain + the measurement is noisy
        P_tag = (d_tag_d_robot @ P_robot @ d_tag_d_robot.T) + d_tag_d_meas @ R @ d_tag_d_meas.T
        # new tag's error is tied to the robot's error
        P_tag_vs_all = d_tag_d_robot @ P_robot_vs_all

        self.ekf.P = np.block([[P,              P_tag_vs_all.T],
                               [P_tag_vs_all,   P_tag]])
        self.ekf.x = np.vstack([state, tag_xy])


        self.landmarks[tag_id] = n

        # update filterpy intrinsics
        self.ekf.dim_x = n + 2
        self.ekf._I = np.eye(n + 2)

    def landmark_map(self):
        # returns all tag estimates and uncertainties for current frame
        result = {}
        for tag_id, row in self.landmarks.items():
            # tag x,y current estimate
            position = self.ekf.x[row:row + 2, 0].copy()
            # tag 2x2 current uncertainty
            covariance = self.ekf.P[row:row + 2, row:row + 2].copy()
            result[tag_id] = (position, covariance)
        return result