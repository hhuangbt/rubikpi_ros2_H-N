import math
import time

import rclpy
import tf2_ros

from waypoint_follower.core import config as cfg
from waypoint_follower.core.utils import wrap_to_pi

from geometry_msgs.msg import PoseStamped
from dataclasses import dataclass

import numpy as np


@dataclass
class TagObservation:
    tag_id: int
    z: np.ndarray        # (2, 1): tag position from the robot centre, [forward, left] (m)
    range: float         # m, camera to tag
    bearing: float       # rad, left of the camera axis is positive

# nz must be below this for a tag to count as seen from the front (see pose_from_tag).
MAX_FACING = -math.cos(cfg.MAX_VIEW_ANGLE)

def _tag_heading_in_camera(q):
    # Tag's z axis (its normal, pointing into the tag) in the camera frame,
    # projected onto the horizontal plane (camera x-z).
    nx = 2.0 * (q.x * q.z + q.y * q.w)
    nz = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    return math.atan2(-nx, nz)   # counter-clockwise angle from camera-forward


def pose_from_tag(tf_msg, tag_world_pose, robot_yaw=None):
    """
    Estimate the robot pose given seen Tag
    return None if the detection is not trustworthy.

    Optical: z forward, x right, y down.
    Robot: x forward, y left, z up.
    """

    tx = tf_msg.transform.translation.x
    # ty = tf_msg.transform.translation.y
    tz = tf_msg.transform.translation.z

    # check if tag in range
    if tz <= 0.0 or tz > cfg.TAG_DISTANCE_LIMIT:
        return None

    # check if tag in readable yaw
    if abs(math.atan2(tx, tz)) > cfg.MAX_TAG_BEARING:
        return None

    q = tf_msg.transform.rotation

    # Tag z axis measured along camera forward.
    # nz > 0 tag somehow seen from behind;
    # nz close to 0 really oblique angle viewing tag from.
    nz = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    if nz > MAX_FACING:
        return None

    yaw_cam_tag = _tag_heading_in_camera(q)
    tag_x_world, tag_y_world, tag_yaw_world = tag_world_pose

    # convert tag to camera
    rel_x_cam = tz
    rel_y_cam = -tx

    if robot_yaw is None:
        robot_yaw = wrap_to_pi(tag_yaw_world - yaw_cam_tag)
    else:
        robot_yaw = wrap_to_pi(robot_yaw + cfg.CAMERA_YAW_IN_BASE)   # gyro heading, not the tag's
    c = math.cos(robot_yaw)
    s = math.sin(robot_yaw)

    robot_x = tag_x_world - (c * rel_x_cam - s * rel_y_cam)
    robot_y = tag_y_world - (s * rel_x_cam + c * rel_y_cam)

    # Move from camera position to robot centre.
    if abs(cfg.CAMERA_X_IN_BASE) > 1e-6 or abs(cfg.CAMERA_Y_IN_BASE) > 1e-6:
        robot_x -= c * cfg.CAMERA_X_IN_BASE - s * cfg.CAMERA_Y_IN_BASE
        robot_y -= s * cfg.CAMERA_X_IN_BASE + c * cfg.CAMERA_Y_IN_BASE

    robot_yaw = wrap_to_pi(robot_yaw - cfg.CAMERA_YAW_IN_BASE)
    return robot_x, robot_y, robot_yaw


class TagLocalization:
    """
    Estimate robot pose in the world using known AprilTag landmark poses.

    Coordinate convention for this simplified 2D implementation:
      world x: forward direction of initial robot pose
      world y: left direction
      yaw: counter-clockwise rotation around vertical axis

    cfg.TAG_MAP format:
      { tag_id: (x_world, y_world, yaw_world) }
    yaw_world is the direction the tag FACES (its outward normal, toward a viewer).

    Expects TF frames tag_0, tag_1, ... published relative to cfg.CAMERA_FRAME.

    Per call, only the NEAREST valid tag is used (nearest = smallest forward
    distance), because pose error grows with range and tags that disagree
    should not be averaged together.
    """

    def __init__(self, node):
        self.node = node

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, node)

        self.last_visual_time = None
        self.filtered_pose = None  # (x, y, yaw)

        self.frame = "world_frame"
        self.pose_pub = node.create_publisher(PoseStamped, "pose_topic", 10)

        self.fresh = False        # True only when a NEW detection arrived since the last call
        self.last_ids = []        # ids of the tag used (list of one)
        self.last_range = None    # distance to the tag used (m)
        self._last_key = None

        self._last_stamp = {}     # tag_id -> stamp of the detection already handed out

    # def measure_pose(self, robot_yaw=None):
    #     """
    #     Return (x, y, yaw, 1) from the nearest valid tag, or None if none is usable.
    #     Check self.fresh to know whether it is a new measurement.

    #     Should be called whenever a tag is visible
    #     """
    #     candidates = []  # (range, tag_id, (x, y, yaw), stamp_key)

    #     # iterate over our possible tags
    #     for tag_id, tag_world_pose in cfg.GROUND_TRUTH_MAP.items():
    #         tag_frame = f"{cfg.TAG_FRAME_PREFIX}{tag_id}"
    #         try:
    #             tf_msg = self.tf_buffer.lookup_transform(
    #                 cfg.CAMERA_FRAME, tag_frame, rclpy.time.Time()  # type: ignore
    #             )
    #         except Exception:
    #             continue

    #         stamp = tf_msg.header.stamp
    #         age = (self.node.get_clock().now() - rclpy.time.Time.from_msg(stamp)).nanoseconds * 1e-9  # type: ignore
    #         if age > cfg.MAX_TAG_AGE:
    #             continue

    #         # estimate robot pose from tag
    #         est = pose_from_tag(tf_msg, tag_world_pose, robot_yaw)
    #         if est is None:
    #             continue

    #         # collect all candidate positions
    #         candidates.append(
    #             (tf_msg.transform.translation.z, tag_id, est, (stamp.sec, stamp.nanosec))
    #         )

    #     self.last_ids = []
    #     if not candidates:
    #         self.fresh = False
    #         return None


    #     rng, tag_id, raw_pose, stamp_key = min(candidates, key=lambda c: c[0])
    #     self.last_ids = [tag_id]
    #     self.last_range = rng

    #     key = (tag_id, stamp_key)
    #     self.fresh = key != self._last_key
    #     self._last_key = key
    #     if not self.fresh and self.filtered_pose is not None:
    #         fx, fy, fyaw = self.filtered_pose
    #         return fx, fy, fyaw, 1

    #     gap = self.last_visual_time is None or time.time() - self.last_visual_time > cfg.MAX_TAG_AGE
    #     # TAG_FILTER_ALPHA >= 1.0 means no smoothing (use the raw measurement).
    #     if self.filtered_pose is None or gap or cfg.TAG_FILTER_ALPHA >= 1.0:
    #         self.filtered_pose = raw_pose
    #     else:
    #         old_x, old_y, old_yaw = self.filtered_pose
    #         a = cfg.TAG_FILTER_ALPHA
    #         x, y, yaw = raw_pose
    #         self.filtered_pose = (
    #             (1.0 - a) * old_x + a * x,
    #             (1.0 - a) * old_y + a * y,
    #             wrap_to_pi(old_yaw + a * wrap_to_pi(yaw - old_yaw)),
    #         )

    #     self.last_visual_time = time.time()
    #     fx, fy, fyaw = self.filtered_pose
    #     self._publish_pose(fx, fy, fyaw)
    #     return fx, fy, fyaw, 1

    def _publish_pose(self, x, y, yaw):
        msg = PoseStamped()
        # timestamp
        msg.header.stamp = self.node.get_clock().now().to_msg()
        # frame
        msg.header.frame_id = self.frame

        # pose
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.orientation.w = math.cos(yaw / 2.0)

        self.pose_pub.publish(msg)

    def measure_tags(self):
        """
        Every tag that has been newly detected since last call
        DOES NOT BASE OFF OF HARDCODED TAG LOCATIONS OR ASSUMES ANY NUMBER OF TAGS
            does assume the tags will have ids that could be between 1-7, however
        """
        observations = []
        now = self.node.get_clock().now()

        for tag_id in cfg.TAG_IDS:
            try:
                tf_msg = self.tf_buffer.lookup_transform(
                    cfg.CAMERA_FRAME, 
                    f"{cfg.TAG_FRAME_PREFIX}{tag_id}", 
                    rclpy.time.Time()  # type: ignore
                )
            except Exception:
                continue

            # only new detections, and not stale ones left in buffer
            stamp = tf_msg.header.stamp
            stamp_key = (stamp.sec, stamp.nanosec)
            if self._last_stamp.get(tag_id) == stamp_key:
                continue
            age = (now - rclpy.time.Time.from_msg(stamp)).nanoseconds * 1e-9  # type: ignore
            if age > cfg.MAX_TAG_AGE:
                continue
            self._last_stamp[tag_id] = stamp_key

            # does tag loc make sense?
            tx = tf_msg.transform.translation.x
            tz = tf_msg.transform.translation.z
            if tz <= 0.0 or tz > cfg.TAG_DISTANCE_LIMIT:
                continue

            # does tag bearing make sense?
            bearing = math.atan2(-tx, tz)
            if abs(bearing) > cfg.MAX_TAG_BEARING:
                continue

            q = tf_msg.transform.rotation
            nz = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
            if nz > MAX_FACING:            # seen from behind or too edge-on
                continue

            # tag position from the camera, then from the robot center
            tag_range = math.hypot(tx, tz)
            cam_forward = tag_range * math.cos(bearing)
            cam_left = tag_range * math.sin(bearing)
            z = np.array([[cam_forward  + cfg.CAMERA_X_IN_BASE],
                          [cam_left     + cfg.CAMERA_Y_IN_BASE]])

            observations.append(TagObservation(tag_id, z, tag_range, bearing))

        return observations