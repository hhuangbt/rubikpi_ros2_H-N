class Kinematics:
    def __init__(self):
        self.motor_cmd_max = 0.5
        self.forward_speed_mps = 0.2795
        self.base_forward_cmd = 0.3
        self.left_forward_scale = 1.0
        self.right_forward_scale = 0.645

        self.left_ratio = self.forward_speed_mps / (self.base_forward_cmd * self.left_forward_scale)
        self.right_ratio = self.forward_speed_mps / (self.base_forward_cmd * self.right_forward_scale)

        self.turn_cmd = 0.42

        self.wheel_diam = 0.075 # m
        self.track_width = 0.125 # m
        self.usable_track_width = 0.37 # m

        # ratio of angular velocity to command values (-0.5 to 0.5)
        self.omega_per_cmd = 2 * self.forward_speed_mps / (self.base_forward_cmd * self.usable_track_width)

    # information to send to the motors controlling wheels
    # IK
    def to_wheels(self, v, omega):
        # using diff drive model
        # so wheel speeds for left and right
        # v_L = v - omega * (w/2)
        # v_r = v + omega * (w/2)
        # w is track width, v is velocity, omega is angular velocity

        v_left = v - omega * (self.usable_track_width / 2)
        v_right = v + omega * (self.usable_track_width / 2)

        left_cmd = v_left / self.left_ratio
        right_cmd = v_right / self.right_ratio

        return left_cmd, right_cmd


    # information received from the motors controlling wheels
    # FK
    def from_wheels(self, left_cmd, right_cmd):
        # using diff drive model
        # from cmds calculate wheel v and omega
        v_left = left_cmd * self.left_ratio
        v_right = right_cmd * self.right_ratio

        v = (v_right + v_left) / 2
        omega = (v_right - v_left) / self.usable_track_width

        return v, omega