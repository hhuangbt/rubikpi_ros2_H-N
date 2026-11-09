import math

from waypoint_follower.core import config as cfg


class WheelModel:
    """
    Shared differential-drive model. Subclasses only decide how a wheel speed (m/s)
    maps to a motor command and back.

      body (v, omega) -> wheel speeds -> motor commands      (to_wheels, IK)
      motor commands -> wheel speeds -> body (v, omega)      (from_wheels, FK)
    """

    def __init__(self, width, drive_width=None):
        self.motor_cmd_max = 0.5
        self.width = width          # m, track width the body/wheel split uses
        # m, track width for steering while driving (skid steer: much wider than the real one)
        self.drive_width = width if drive_width is None else drive_width
        self.turn_cmd = 0.35        # motor command for in-place turns (subclasses may override)

    # information to send to the motors controlling wheels
    # IK
    def to_wheels(self, v, omega):
        # using diff drive model
        # so wheel speeds for left and right
        # v_L = v - omega * (w/2)
        # v_r = v + omega * (w/2)
        # w is track width, v is velocity, omega is angular velocity
        width = self.width if v == 0.0 else self.drive_width
        v_left = v - omega * (width / 2)
        v_right = v + omega * (width / 2)
        return self._speeds_to_cmds(v_left, v_right, turning=(v == 0.0))

    # information received from the motors controlling wheels
    # FK
    def from_wheels(self, left_cmd, right_cmd):
        # using diff drive model
        # from cmds calculate wheel v and omega
        v_left, v_right = self._cmds_to_speeds(left_cmd, right_cmd)
        width = self.width if self._is_turn(left_cmd, right_cmd) else self.drive_width
        v = (v_right + v_left) / 2
        omega = (v_right - v_left) / width
        return v, omega

    @staticmethod
    def _is_turn(left_cmd, right_cmd):
        # an in-place turn sends equal and opposite commands (to_wheels with v = 0);
        # a hard steer while driving can also have opposite signs, but not equal sizes
        return left_cmd * right_cmd < 0.0 and abs(left_cmd + right_cmd) < 1e-6

    def _speeds_to_cmds(self, v_left, v_right, turning):
        raise NotImplementedError

    def _cmds_to_speeds(self, left_cmd, right_cmd):
        raise NotImplementedError


class RatioKinematics(WheelModel):
    """
    Old model: command proportional to wheel speed, one ratio per wheel, and an
    effective track width to account for skid-steer turning.
    """

    def __init__(self):
        self.forward_speed_mps = 0.327
        self.base_forward_cmd = 0.3
        self.left_forward_scale = 1.0
        self.right_forward_scale = 0.75

        self.left_ratio = self.forward_speed_mps / (self.base_forward_cmd * self.left_forward_scale)
        self.right_ratio = self.forward_speed_mps / (self.base_forward_cmd * self.right_forward_scale)

        self.wheel_diam = 0.075 # m
        self.track_width = 0.125 # m
        # since the robot has 4 wheels, turning means the wheels skid/slip when turning which is slower
        # than the two wheeled model would predict (since in two wheeled both wheels turning arcs align, since
        # there is only one axle center to rotate around, but here we have two axle centers so either must slip)
        # so we add this slip factor to adjust for the actual time it takes
        self.tw_multiplier = 4.8
        self.effective_width = self.track_width * self.tw_multiplier

        super().__init__(width=self.effective_width)
        self.turn_cmd = 0.35

        # ratio of angular velocity to command values (-0.5 to 0.5)
        self.omega_per_cmd = 2 * self.forward_speed_mps / (self.base_forward_cmd * self.effective_width)

    def _speeds_to_cmds(self, v_left, v_right, turning):
        return v_left / self.left_ratio, v_right / self.right_ratio

    def _cmds_to_speeds(self, left_cmd, right_cmd):
        return left_cmd * self.left_ratio, right_cmd * self.right_ratio


class DeadzoneKinematics(WheelModel):
    """
    Wheel model with a motor deadzone (based on hw2 reference solution)

    each wheel needs "deadzone" of command before it moves
    speeds up by "slope" m/s per unit of command:

        command = sign(v_wheel) * (deadzone + |v_wheel| / slope)

    Separate (deadzone, slope) per wheel for driving, and another pair for turning in
    place.
    """

    def __init__(self):
        super().__init__(width=cfg.WHEEL_BASE, drive_width=cfg.WHEEL_BASE_DRIVE)

        self.drive_left = cfg.WHEEL_DRIVE_LEFT      # (deadzone, slope)
        self.drive_right = cfg.WHEEL_DRIVE_RIGHT
        self.turn_left = cfg.WHEEL_TURN_LEFT
        self.turn_right = cfg.WHEEL_TURN_RIGHT

        # command for an in-place turn at TURN_RATE (used by turn_to_heading's bang-bang turn)
        _, self.turn_cmd = self.to_wheels(0.0, cfg.TURN_RATE)

    @staticmethod
    def _speed_to_cmd(v_wheel, deadzone, slope):
        if v_wheel == 0.0:
            return 0.0
        return math.copysign(deadzone + abs(v_wheel) / slope, v_wheel)

    @staticmethod
    def _cmd_to_speed(cmd, deadzone, slope):
        moving = max(0.0, abs(cmd) - deadzone)
        return math.copysign(moving * slope, cmd)

    def _speeds_to_cmds(self, v_left, v_right, turning):
        # pure rotation uses the turning fit, anything with forward speed the driving fit
        left, right = (self.turn_left, self.turn_right) if turning else (self.drive_left, self.drive_right)
        return self._speed_to_cmd(v_left, *left), self._speed_to_cmd(v_right, *right)

    def _cmds_to_speeds(self, left_cmd, right_cmd):
        # which fit applies: equal and opposite commands = turning in place
        turning = self._is_turn(left_cmd, right_cmd)
        left, right = (self.turn_left, self.turn_right) if turning else (self.drive_left, self.drive_right)
        return self._cmd_to_speed(left_cmd, *left), self._cmd_to_speed(right_cmd, *right)


# old name, so existing code (calibrate.py) that builds Kinematics() keeps working
Kinematics = RatioKinematics

KINEMATICS = {
    "ratio": RatioKinematics,
    "deadzone": DeadzoneKinematics,
}


def make_kinematics(name=None):
    name = cfg.WHEEL_MODEL if name is None else name
    if name not in KINEMATICS:
        raise ValueError(f"Unknown wheel model '{name}'. Options: {sorted(KINEMATICS)}")
    return KINEMATICS[name]()