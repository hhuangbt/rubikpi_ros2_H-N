import math
import time

import rclpy
import tf2_ros

from waypoint_follower.utils import wrap_to_pi

from geometry_msgs.msg import PoseStamped


class TagLocalization:
    """
    Estimate robot pose in the world using known AprilTag landmark poses.

    Coordinate convention for this simplified 2D implementation:
      world x: forward direction of initial robot pose
      world y: left direction
      yaw: counter-clockwise rotation around vertical axis

    tag_map format:
      { tag_id: (x_world, y_world, yaw_world) }
    yaw_world is the direction the tag FACES (its outward normal, toward a viewer).

    Expects TF frames tag_0, tag_1, ... published relative to camera_frame.

    Per call, only the NEAREST valid tag is used (nearest = smallest forward
    distance), because pose error grows with range and tags that disagree
    should not be averaged together.
    """

    def __init__(
        self,
        node,
        tag_map,
        camera_frame="camera_color_optical_frame",
        tag_frame_prefix="tag_",
        max_tag_age=0.5,
        filter_alpha=1.0,
        camera_x_in_base=0.0,
        camera_y_in_base=0.0,
        camera_yaw_in_base=0.0,
        tag_distance_limit=2.0,      # ignore tags farther than this (m, along camera forward)
        max_view_angle=math.radians(60.0),  # ignore tags seen outside this range
    ):
        self.node = node
        self.tag_map = tag_map

        self.camera_frame = camera_frame
        self.tag_frame_prefix = tag_frame_prefix

        self.max_tag_age = max_tag_age
        #Avoid oscillation
        self.filter_alpha = filter_alpha

        self.camera_x_in_base = camera_x_in_base
        self.camera_y_in_base = camera_y_in_base
        self.camera_yaw_in_base = camera_yaw_in_base

        self.tag_distance_limit = tag_distance_limit
        self.max_facing = -math.cos(max_view_angle)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, node)

        self.last_visual_time = None
        self.filtered_pose = None  # (x, y, yaw)

        self.frame = "world_frame"
        self.pose_pub = node.create_publisher(PoseStamped, "pose_topic", 10)

        self.fresh = False        # True only when a NEW detection arrived since the last call
        self.last_ids = []        # id of the tag used
        self.last_range = None    # distance to the tag used (m)
        self._last_key = None

    def estimate_robot_pose(self):
        """
        Return (x, y, yaw, 1) from the nearest valid tag, or None if none is usable.
        Check self.fresh to know whether it is a new measurement.
        """
        candidates = []  # (range, tag_id, (x, y, yaw), stamp_key)

        for tag_id, tag_world_pose in self.tag_map.items():
            tag_frame = f"{self.tag_frame_prefix}{tag_id}"
            try:
                tf_msg = self.tf_buffer.lookup_transform(
                    self.camera_frame, tag_frame, rclpy.time.Time()  # type: ignore
                )
            except Exception:
                continue

            stamp = tf_msg.header.stamp
            age = (self.node.get_clock().now() - rclpy.time.Time.from_msg(stamp)).nanoseconds * 1e-9  # type: ignore
            if age > self.max_tag_age:
                continue

            est = self._pose_from_single_tag(tf_msg, tag_world_pose)
            if est is None:
                continue
            candidates.append(
                (tf_msg.transform.translation.z, tag_id, est, (stamp.sec, stamp.nanosec))
            )

        self.last_ids = []
        if not candidates:
            self.fresh = False
            return None

        rng, tag_id, raw_pose, stamp_key = min(candidates, key=lambda c: c[0])
        self.last_ids = [tag_id]
        self.last_range = rng

        key = (tag_id, stamp_key)
        self.fresh = key != self._last_key
        self._last_key = key
        if not self.fresh and self.filtered_pose is not None:
            fx, fy, fyaw = self.filtered_pose
            return fx, fy, fyaw, 1

        gap = self.last_visual_time is None or time.time() - self.last_visual_time > self.max_tag_age
        if self.filtered_pose is None or gap or self.filter_alpha >= 1.0:
            self.filtered_pose = raw_pose
        else:
            old_x, old_y, old_yaw = self.filtered_pose
            a = self.filter_alpha
            x, y, yaw = raw_pose
            self.filtered_pose = (
                (1.0 - a) * old_x + a * x,
                (1.0 - a) * old_y + a * y,
                wrap_to_pi(old_yaw + a * wrap_to_pi(yaw - old_yaw)),
            )

        self.last_visual_time = time.time()
        fx, fy, fyaw = self.filtered_pose
        self._publish_pose(fx, fy, fyaw)
        return fx, fy, fyaw, 1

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

    def _pose_from_single_tag(self, tf_msg, tag_world_pose):
        """
        Given T_camera_tag and known T_world_tag, estimate the robot pose, or
        return None if the detection is not trustworthy.

        Optical frame: z forward, x right, y down.
        Robot base: x forward, y left, z up.
        """

        tx = tf_msg.transform.translation.x
        # ty = tf_msg.transform.translation.y
        tz = tf_msg.transform.translation.z

        if tz <= 0.0 or tz > self.tag_distance_limit:
            return None

        q = tf_msg.transform.rotation

        # Tag z axis measured along camera forward.
        # nz > 0 tag somehow seen from behind;
        # nz close to 0 really oblique angle viewing tag from.
        nz = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        if nz > self.max_facing:
            return None

        yaw_cam_tag = self._tag_heading_in_camera(q)
        tag_x_world, tag_y_world, tag_yaw_world = tag_world_pose

        # convert tag to camera
        rel_x_cam = tz
        rel_y_cam = -tx

        robot_yaw = wrap_to_pi(tag_yaw_world - yaw_cam_tag)
        c = math.cos(robot_yaw)
        s = math.sin(robot_yaw)

        robot_x = tag_x_world - (c * rel_x_cam - s * rel_y_cam)
        robot_y = tag_y_world - (s * rel_x_cam + c * rel_y_cam)

        # Move from camera position to robot centre.
        if abs(self.camera_x_in_base) > 1e-6 or abs(self.camera_y_in_base) > 1e-6:
            robot_x -= c * self.camera_x_in_base - s * self.camera_y_in_base
            robot_y -= s * self.camera_x_in_base + c * self.camera_y_in_base

        robot_yaw = wrap_to_pi(robot_yaw - self.camera_yaw_in_base)
        return robot_x, robot_y, robot_yaw

    # def _yaw_from_quaternion(self, q):
    #     siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    #     cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    #     return math.atan2(siny_cosp, cosy_cosp)

    def _tag_heading_in_camera(self, q):
        # Tag's z axis (its normal, pointing into the tag) in the camera frame,
        # projected onto the horizontal plane (camera x-z).
        nx = 2.0 * (q.x * q.z + q.y * q.w)
        nz = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        return math.atan2(-nx, nz)   # counter-clockwise angle from camera-forward

    # def _average_angles(self, angles):
    #     sx = sum(math.cos(a) for a in angles)
    #     sy = sum(math.sin(a) for a in angles)
    #     return math.atan2(sy, sx)

    def visual_is_recent(self):
        if self.last_visual_time is None:
            return False
        return time.time() - self.last_visual_time < self.max_tag_age