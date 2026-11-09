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

    def observe(self, tag_id, z, R) -> Correction:
        # SLAM: one tag seen at z (robot frame, [forward, left]) with noise R
        raise NotImplementedError

    def _measurement_noise(self, rng):
        # R for a tag at distance rng (m)
        raise NotImplementedError

    def landmark_map(self):
        # SLAM only: {tag_id: (position (2,), covariance (2, 2))}; empty for non-SLAM estimators
        return {}


# estimator classes live in their own files (imported here, after the shared types above)
from waypoint_follower.estimation.filter_classes import current_estimator, ekf_estimator, ekf_slam

ESTIMATORS = {
    "current": current_estimator.CurrentEstimator,
    "ekf": ekf_estimator.EKFEstimator,
    "ekfslam": ekf_slam.EKFSlam,
}

def make_estimator(name=None) -> Estimator:
    name = cfg.ESTIMATOR if name is None else name
    if name not in ESTIMATORS:
        raise ValueError(f"Unknown estimator '{name}'. Options: {sorted(ESTIMATORS)}")
    return ESTIMATORS[name]()