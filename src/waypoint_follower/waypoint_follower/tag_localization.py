import math
import time

import rclpy
import tf2_ros

from waypoint_follower.utils import wrap_to_pi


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

    If your TF direction is reversed, set lookup order accordingly.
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
        self.filter_alpha = filter_alpha

        # camera pose expressed in base frame.
        # For first implementation, you can keep these as zero.
        self.camera_x_in_base = camera_x_in_base
        self.camera_y_in_base = camera_y_in_base
        self.camera_yaw_in_base = camera_yaw_in_base

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, node)

        self.last_visual_time = None
        self.filtered_pose = None  # (x, y, yaw)

    def estimate_robot_pose(self):
        """
        Return visual robot pose estimate:
          (x, y, yaw, number_of_tags_used)

        If no valid tag is detected, return None.
        """

        estimates = []

        for tag_id, tag_world_pose in self.tag_map.items():
            tag_frame = f"{self.tag_frame_prefix}{tag_id}"

            try:
                # We want T_camera_tag.
                tf_msg = self.tf_buffer.lookup_transform(
                    self.camera_frame,
                    tag_frame,
                    rclpy.time.Time()
                )
            except Exception:
                continue

            est = self._pose_from_single_tag(tf_msg, tag_world_pose)
            if est is not None:
                estimates.append(est)

        if not estimates:
            return None

        x = sum(p[0] for p in estimates) / len(estimates)
        y = sum(p[1] for p in estimates) / len(estimates)
        yaw = self._average_angles([p[2] for p in estimates])

        raw_pose = (x, y, yaw)

        if self.filtered_pose is None:
            self.filtered_pose = raw_pose
        else:
            old_x, old_y, old_yaw = self.filtered_pose
            a = self.filter_alpha

            filt_x = (1.0 - a) * old_x + a * x
            filt_y = (1.0 - a) * old_y + a * y
            yaw_error = wrap_to_pi(yaw - old_yaw)
            filt_yaw = wrap_to_pi(old_yaw + a * yaw_error)

            self.filtered_pose = (filt_x, filt_y, filt_yaw)

        self.last_visual_time = time.time()

        fx, fy, fyaw = self.filtered_pose
        return fx, fy, fyaw, len(estimates)

    def _pose_from_single_tag(self, tf_msg, tag_world_pose):
        """
        Given T_camera_tag and known T_world_tag, estimate T_world_base.

        This is a simplified planar method. It uses x/y translation and yaw only.

        Important:
        AprilTag optical-frame axes may not match the robot planar frame.
        You may need to adjust the mapping depending on your camera frame.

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

        q = tf_msg.transform.rotation
        yaw_cam_tag = self._yaw_from_quaternion(q)

        tag_x_world, tag_y_world, tag_yaw_world = tag_world_pose

        # Convert camera optical translation to robot planar relative translation.
        #
        # If your camera frame is optical:
        #   z is forward distance
        #   x is right
        #   therefore robot-frame y is -x
        #
        # If your TF already uses base_link-like axes, change this to:
        #   rel_x = tx
        #   rel_y = ty
        rel_x_cam = tz
        rel_y_cam = -tx

        # Approximate bearing from camera to tag in camera/base coordinates.
        rel_yaw_cam_to_tag = math.atan2(rel_y_cam, rel_x_cam)

        # If the tag's orientation in world is known and reliable, yaw could be estimated
        # from orientation too. In practice, translation bearing is often more stable for
        # short homework demos.
        #
        # Robot position is:
        #   p_tag_world = p_robot_world + R(robot_yaw) * p_tag_robot
        #
        # We need robot_yaw. Approximate it using tag orientation:
        #
        # This line may need a constant offset depending on tag frame orientation.
        robot_yaw = wrap_to_pi(tag_yaw_world - yaw_cam_tag)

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

    def _average_angles(self, angles):
        sx = sum(math.cos(a) for a in angles)
        sy = sum(math.sin(a) for a in angles)
        return math.atan2(sy, sx)

    def visual_is_recent(self):
        if self.last_visual_time is None:
            return False
        return time.time() - self.last_visual_time < self.max_tag_age