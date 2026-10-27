#!/usr/bin/env python3
"""
Standalone AprilTag pose monitor (no IMU, no motors).

Pretends every visible tag sits exactly where tag_map says, and reports where
the robot must be in the world frame for the camera to see it that way.
Pick the robot up, hold a tag in front of it, read x / y / yaw.

Publishes:
  /robot_pose_world   geometry_msgs/PoseStamped  (frame: world_frame)
  TF                  world_frame -> robot_base_est

Run (after sourcing install/setup.bash):
  python3 -m waypoint_follower.tag_pose_monitor
  python3 -m waypoint_follower.tag_pose_monitor --ros-args -p only_tag:=1
  python3 -m waypoint_follower.tag_pose_monitor --ros-args -p filter_alpha:=1.0   # raw, unfiltered
"""
import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_ros import TransformBroadcaster

from waypoint_follower.tag_localization import TagLocalization

# Keep identical to tag_map in waypoint_follower_hw2.py
TAG_MAP = {
    0: (1.6,  0.0,  math.pi),
    1: (1.0,  2.6, -0.5 * math.pi),
    2: (-0.6, 2.0,  0.0),
    3: (0.0, -0.5,  0.5 * math.pi),
}


class TagPoseMonitor(Node):
    def __init__(self):
        super().__init__('tag_pose_monitor')

        self.declare_parameter('only_tag', -1)          # -1 = use every tag in TAG_MAP
        self.declare_parameter('filter_alpha', 0.35)    # 1.0 = no smoothing
        self.declare_parameter('rate_hz', 20.0)

        only_tag = self.get_parameter('only_tag').value
        tag_map = TAG_MAP if only_tag < 0 else {only_tag: TAG_MAP[only_tag]} # type: ignore
        self.loc = TagLocalization(
            node=self,
            tag_map=tag_map,
            camera_frame='camera_frame',
            tag_frame_prefix='tag_',
            filter_alpha=self.get_parameter('filter_alpha').value, # type: ignore

            camera_x_in_base=0.09,
        )
        # Replace the class's default 'pose_topic' publisher with a clearer name.
        self.loc.pose_pub = self.create_publisher(PoseStamped, 'robot_pose_world', 10)
        self.tf_br = TransformBroadcaster(self)

        self.create_timer(1.0 / self.get_parameter('rate_hz').value, self.tick) # type: ignore
        self.create_timer(0.25, self.report)
        self.latest = None
        self.get_logger().info(f'Monitoring tags {sorted(tag_map)}; publishing /robot_pose_world') # type: ignore

        self.last_good = None
        self.last_good_time = 0.0

    def tick(self):
        result = self.loc.estimate_robot_pose()   # also publishes the PoseStamped
        if result is None:
            self.latest = None
            return
        x, y, yaw, n = result
        self.latest = (x, y, yaw, n)
        if not self.loc.fresh:
            return
        self.last_good = self.latest
        self.last_good_time = self.get_clock().now().nanoseconds * 1e-9

        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.loc.frame
        t.child_frame_id = 'robot_base_est'
        t.transform.translation.x = x
        t.transform.translation.y = y
        t.transform.rotation.z = math.sin(yaw / 2.0)
        t.transform.rotation.w = math.cos(yaw / 2.0)
        self.tf_br.sendTransform(t)

    def report(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.last_good is None or now - self.last_good_time > 2.0:
            return
        x, y, yaw, n = self.last_good
        ids = getattr(self.loc, 'last_ids', [])
        self.get_logger().info(
            f'robot in world: x={x:+.3f} m  y={y:+.3f} m  yaw={math.degrees(yaw):+.1f} deg  '
            f'(tags used: {n} {ids})'
        )


def main(args=None):
    rclpy.init(args=args)
    node = TagPoseMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()