class PID:
    """
    Simple PID controller.
    """

    def __init__(self, kp, ki, kd, output_limit=None, integral_limit=None):
        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.output_limit = output_limit
        self.integral_limit = integral_limit

        self.previous_error = 0.0
        self.integral = 0.0
        self.first_run = True

    def reset(self):
        self.previous_error = 0.0
        self.integral = 0.0
        self.first_run = True

    def update(self, error, dt):
        if dt <= 0.0:
            return 0.0

        self.integral += error * dt

        if self.integral_limit is not None:
            self.integral = max(
                -self.integral_limit,
                min(self.integral_limit, self.integral)
            )

        if self.first_run:
            derivative = 0.0
            self.first_run = False
        else:
            derivative = (error - self.previous_error) / dt

        output = (
            self.kp * error +
            self.ki * self.integral +
            self.kd * derivative
        )

        if self.output_limit is not None:
            output = max(-self.output_limit, min(self.output_limit, output))

        self.previous_error = error

        return output