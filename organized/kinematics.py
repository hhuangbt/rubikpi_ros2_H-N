class Kinematics:
    motor_cmd_max = 0.5

    forward_speed_mps =  0.2795

    base_forward_cmd = 0.0
    left_forward_scale = 1.0
    right_forward_scale = 0.645

    turn_cmd = 0.42

    wheel_diam = 0.075 # m
    track_width = 0.125 # m
    usable_track_width = 0.5

    def to_wheels():
        pass

    def from_wheels():
        pass