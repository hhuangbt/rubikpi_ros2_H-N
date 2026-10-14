class Kinematics:
    motor_cmd_max = 0.5

    forward_speed_mps =  0.2795

    base_forward_cmd = 0.3
    left_forward_scale = 1.0
    right_forward_scale = 0.645

    left_cmd_v = forward_speed_mps / (base_forward_cmd * left_forward_scale)
    right_cmd_v = forward_speed_mps / (base_forward_cmd * right_forward_scale)

    turn_cmd = 0.42

    wheel_diam = 0.075 # m
    track_width = 0.125 # m
    usable_track_width = 0.37 # m

    def to_wheels():
        pass

    def from_wheels():
        pass