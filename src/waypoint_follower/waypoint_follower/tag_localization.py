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
      {
        tag_id: (x_world, y_world, yaw_world)
      }

    This class assumes that each AprilTag frame is named like:
      tag_0, tag_1, tag_2, ...

    and that the AprilTag package publishes transforms between:
      camera_frame -> tag_i
    """

    def __init__(
        self,
        node,
        tag_map,
        camera_frame="camera_color_optical_frame",
        tag_frame_prefix="tag_",
        max_tag_age=0.5,
        filter_alpha=0.35,
        camera_x_in_base=0.0,
        camera_y_in_base=0.0,
        camera_yaw_in_base=0.0,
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

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, node)

        self.last_visual_time = None
        self.filtered_pose = None  # (x, y, yaw)

        self.frame = "world_frame"
        self.pose_pub = node.create_publisher(PoseStamped, "pose_topic", 10)

        self.tag_distance_limit = 2 # how close the tag should be before we trust its measurements
        self.fresh = False
        self.last_ids = []
        self._last_stamps = {}

    def estimate_robot_pose(self):
        """
        Return visual robot pose estimate:
          (x, y, yaw, number_of_tags_used)
        """

        estimates = []
        self.last_ids = []
        stamps = {}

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
            estimates.append(est)
            self.last_ids.append(tag_id)
            stamps[tag_id] = (stamp.sec, stamp.nanosec)

        if not estimates:
            self.fresh = False
            return None

        # True only if at least one tag has a new detection since the last call.
        self.fresh = stamps != self._last_stamps
        self._last_stamps = stamps
        if not self.fresh and self.filtered_pose is not None:
            fx, fy, fyaw = self.filtered_pose
            return fx, fy, fyaw, len(estimates)

        x = sum(p[0] for p in estimates) / len(estimates)
        y = sum(p[1] for p in estimates) / len(estimates)
        yaw = self._average_angles([p[2] for p in estimates])

        raw_pose = (x, y, yaw)

        if self.filtered_pose is None:
            self.filtered_pose = raw_pose
        else:
            old_x, old_y, old_yaw = self.filtered_pose
            a = self.filter_alpha
            self.filtered_pose = (
                (1.0 - a) * old_x + a * x,
                (1.0 - a) * old_y + a * y,
                wrap_to_pi(old_yaw + a * wrap_to_pi(yaw - old_yaw)),
            )

        self.last_visual_time = time.time()
        fx, fy, fyaw = self.filtered_pose
        self._publish_pose(fx, fy, fyaw)
        return fx, fy, fyaw, len(estimates)
    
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
        Given T_camera_tag and known T_world_tag, estimate T_world_base.

        Common optical frame convention:
          z: forward
          x: right
          y: down

        Robot base convention:
          x: forward
          y: left
          z: up

        In that case, relative position of tag in robot/base plane can often be approximated by:
          tag_x_base = z_camera
          tag_y_base = -x_camera
        """

        tx = tf_msg.transform.translation.x
        ty = tf_msg.transform.translation.y
        tz = tf_msg.transform.translation.z

        if tz > self.tag_distance_limit: 
            return None

        q = tf_msg.transform.rotation
        # yaw_cam_tag = self._yaw_from_quaternion(q)
        yaw_cam_tag = self._tag_heading_in_camera(q)

        tag_x_world, tag_y_world, tag_yaw_world = tag_world_pose

        # Convert camera optical translation to robot planar relative translation.
        rel_x_cam = tz
        rel_y_cam = -tx

        # Approximate bearing from camera to tag in camera/base coordinates.
        rel_yaw_cam_to_tag = math.atan2(rel_y_cam, rel_x_cam)

        # Robot position is:
        #   p_tag_world = p_robot_world + R(robot_yaw) * p_tag_robot
        robot_yaw = wrap_to_pi(tag_yaw_world - yaw_cam_tag)
        # robot_yaw = wrap_to_pi(tag_yaw_world - yaw_cam_tag + math.pi)

        c = math.cos(robot_yaw)
        s = math.sin(robot_yaw)

        # p_robot = p_tag - R(robot_yaw) * p_tag_robot
        robot_x = tag_x_world - (c * rel_x_cam - s * rel_y_cam)
        robot_y = tag_y_world - (s * rel_x_cam + c * rel_y_cam)

        # Correct for camera offset from base.
        if abs(self.camera_x_in_base) > 1e-6 or abs(self.camera_y_in_base) > 1e-6:
            cc = math.cos(robot_yaw)
            ss = math.sin(robot_yaw)
            robot_x -= cc * self.camera_x_in_base - ss * self.camera_y_in_base
            robot_y -= ss * self.camera_x_in_base + cc * self.camera_y_in_base

        robot_yaw = wrap_to_pi(robot_yaw - self.camera_yaw_in_base)

        return robot_x, robot_y, robot_yaw

    def _yaw_from_quaternion(self, q):
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def _tag_heading_in_camera(self, q):
        # Tag's z axis (its normal, pointing into the tag) in the camera frame,
        # projected onto the horizontal plane (camera x-z).
        nx = 2.0 * (q.x * q.z + q.y * q.w)
        nz = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        return math.atan2(-nx, nz)   # counter-clockwise angle from camera-forward

    def _average_angles(self, angles):
        sx = sum(math.cos(a) for a in angles)
        sy = sum(math.sin(a) for a in angles)
        return math.atan2(sy, sx)

    def visual_is_recent(self):
        if self.last_visual_time is None:
            return False
        return time.time() - self.last_visual_time < self.max_tag_age