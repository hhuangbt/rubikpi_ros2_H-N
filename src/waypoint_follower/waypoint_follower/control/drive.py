import time

import rclpy
from std_msgs.msg import Float32MultiArray

from waypoint_follower.core import config as cfg
from waypoint_follower.core.utils import clip


class Drive:
    def __init__(self, node, kinematics):
        self.node = node
        self.kin = kinematics
        self.pub = node.create_publisher(Float32MultiArray, 'motor_commands', 10)
        self.last_v_cmd = 0.0
        self.last_omega_cmd = 0.0

    def publish_motor(self, left_cmd, right_cmd):
        left_cmd = clip(left_cmd, -self.kin.motor_cmd_max, self.kin.motor_cmd_max)
        right_cmd = clip(right_cmd, -self.kin.motor_cmd_max, self.kin.motor_cmd_max)

        msg = Float32MultiArray()
        msg.data = [float(left_cmd), float(right_cmd)]
        self.pub.publish(msg)
        return left_cmd, right_cmd

    def stop_robot(self, duration=0.3):
        start = time.time()
        while rclpy.ok() and time.time() - start < duration:
            rclpy.spin_once(self.node, timeout_sec=0.01)
            self.publish_motor(0.0, 0.0)
            time.sleep(0.02)

    def publish_velocity(self, v, omega):
        """
        Convert desired v, omega to wheel commands and publish.
        Returns the speeds actually commanded after clipping (used for dead reckoning).
        """
        left_cmd, right_cmd = self.kin.to_wheels(v, omega)
        left_cmd, right_cmd = self.publish_motor(left_cmd, right_cmd)

        v_actual, omega_actual = self.kin.from_wheels(left_cmd, right_cmd)

        return v_actual, omega_actual, left_cmd, right_cmd

    def reset_smoothing(self):
        self.last_v_cmd = 0.0
        self.last_omega_cmd = 0.0

    def smooth_command(self, v, omega):
        """
        Limit per-loop change in v and omega to reduce jerky motion.
        """
        dv = clip(v - self.last_v_cmd, -cfg.MAX_V_STEP, cfg.MAX_V_STEP)
        domega = clip(omega - self.last_omega_cmd, -cfg.MAX_OMEGA_STEP, cfg.MAX_OMEGA_STEP)

        self.last_v_cmd += dv
        self.last_omega_cmd += domega
        return self.last_v_cmd, self.last_omega_cmd