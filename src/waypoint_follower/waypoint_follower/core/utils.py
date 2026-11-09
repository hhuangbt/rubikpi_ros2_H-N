import math


def clip(value, low, high):
    return max(low, min(high, value))

def wrap_to_pi(angle):
    """
    Wrap angle to [-pi, pi].
    """
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def yaw_from_quaternion(q):
    """
    Convert quaternion to yaw in radians.
    """
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)

FEET_TO_METERS = 0.3048
def feet_to_meters(waypoints):
    # x, y from feet to meters; theta is already in radians
    return [(x * FEET_TO_METERS, y * FEET_TO_METERS, theta) for x, y, theta in waypoints]