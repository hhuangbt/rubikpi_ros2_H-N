#!/usr/bin/env python3
"""
Standalone AprilTag pose monitor (no IMU, no motors).

Pretends every visible tag sits exactly where cfg.TAG_MAP says, and reports where
the robot must be in the world frame for the camera to see it that way.
Pick the robot up, hold a tag in front of it, read x / y / yaw.

Publishes:
  /robot_pose_world   geometry_msgs/PoseStamped  (frame: world_frame)
  TF                  world_frame -> robot_base_est

Tag map, camera offset and limits all come from config.py, so this always
matches the robot. The two parameters below only override config for this run.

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

from waypoint_follower.core import config as cfg
from waypoint_follower.estimation.tag_localization import TagLocalization


class TagPoseMonitor(Node):
    def __init__(self):
        super().__init__('tag_pose_monitor')

        self.declare_parameter('only_tag', -1)                          # -1 = use every tag in cfg.TAG_MAP
        self.declare_parameter('filter_alpha', cfg.TAG_FILTER_ALPHA)    # 1.0 = no smoothing
        self.declare_parameter('rate_hz', 20.0)

        # TagLocalization reads cfg at call time, and this is a separate process,
        # so overriding cfg here only affects the monitor.
        only_tag = self.get_parameter('only_tag').value
        if only_tag >= 0:  # type: ignore
            cfg.TAG_MAP = {only_tag: cfg.TAG_MAP[only_tag]}  # type: ignore
        cfg.TAG_FILTER_ALPHA = self.get_parameter('filter_alpha').value  # type: ignore

        self.loc = TagLocalization(node=self)
        # Replace the class's default 'pose_topic' publisher with a clearer name.
        self.loc.pose_pub = self.create_publisher(PoseStamped, 'robot_pose_world', 10)
        self.tf_br = TransformBroadcaster(self)

        self.create_timer(1.0 / self.get_parameter('rate_hz').value, self.tick)  # type: ignore
        self.create_timer(0.25, self.report)
        self.latest = None
        self.get_logger().info(f'Monitoring tags {sorted(cfg.TAG_MAP)}; publishing /robot_pose_world') # type: ignore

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