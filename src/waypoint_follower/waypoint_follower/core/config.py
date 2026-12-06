import math

LOOPS = 1

# ---------------------------------------------------------------
# Path planning
# ---------------------------------------------------------------
REPRESENTATION = "visibility"      # "voronoi" (safest) | "visibility" (shortest)
SEARCH = "astar"
SMOOTH_PATH = True              # line-of-sight smoothing of the planned path
LANE_WIDTH = 0.30       # m, width one pass covers (placeholder)
FILLER = "lawnmower"    # "lawnmower" | "spiral" | "trilobite"

# ---------------------------------------------------------------
# Camera mounting (relative to robot centre) and TF frame names
# ---------------------------------------------------------------
CAMERA_FRAME = "camera_frame"
TAG_FRAME_PREFIX = "tag_"
CAMERA_X_IN_BASE = 0.09         # m, camera is ahead of robot centre
CAMERA_Y_IN_BASE = 0.0
CAMERA_YAW_IN_BASE = 0.0

# ---------------------------------------------------------------
# Single-tag measurement validity (used by TagLocalization)
# ---------------------------------------------------------------
MAX_TAG_AGE = 0.5                       # s, ignore TF older than this
TAG_FILTER_ALPHA = 1.0                  # how much to smooth
TAG_DISTANCE_LIMIT = 2.5                # m, ignore tags farther than this
MAX_VIEW_ANGLE = math.radians(60.0)     # ignore tags seen past this angle

MAX_TAG_BEARING = math.radians(40.0)     # ignore tags further than this off the camera axis
MAX_TURN_RATE_FOR_TAG = 0.3            # rad/s, ignore tag fixes while turning faster
SPEED_GAIN = ((0.12, 0.98), (0.20, 0.90), (0.28, 0.85), (0.35, 0.84))  # commanded v -> true/believed distance

# ---------------------------------------------------------------
# Vision fusion into the pose (Pose.fuse_vision)
# ---------------------------------------------------------------
MAX_VISUAL_POSITION_JUMP = 0.5  # m 
MAX_VISUAL_YAW_JUMP = 1.2       # rad
AGREE_POS = 0.12                # m
AGREE_YAW = 0.15                # rad

CLOSE_RANGE = 1.5               # m, trust tag if within range
ALPHA_POS_CLOSE = 0.7
ALPHA_POS_FAR = 0.45
ALPHA_YAW_CLOSE = 0.35
ALPHA_YAW_FAR = 0.20

# ---------------------------------------------------------------
# Startup
# ---------------------------------------------------------------
GYRO_CAL_SECONDS = 2.0

# ---------------------------------------------------------------
# Logging
# ---------------------------------------------------------------
LOG_PERIOD = 0.5 # s between CSV points

# ---------------------------------------------------------------
# Controller: turning
# ---------------------------------------------------------------
STOPPED_RATE = 0.15     # rad/s
YAW_TOLERANCE = 0.175   # rad

PAUSE_TIME = 0.2        # s
SETTLE_TIME = 0.25      # s
COAST_TIME = 0.20       # s
TURN_TIMEOUT = 8.0      # s

# ---------------------------------------------------------------
# Controller: drive-to-pose
# ---------------------------------------------------------------
RHO_TOLERANCE = 0.03        # m
YAW_FINAL_TOLERANCE = 0.15  # rad
POSE_TIMEOUT = 100.0         # s

K_RHO = 0.75
K_ALPHA = 1.4
K_BETA = -0.05

V_MAX = 0.35
V_MIN = 0.12
OMEGA_MAX = 0.55
PREALIGN_TOLERANCE = 0.6    # rad, turn in place first if the target is further off

# Command smoothing (max change per control step)
MAX_V_STEP = 0.08
MAX_OMEGA_STEP = 0.08

MAX_CONTROL_LOOPS = 3

# ---------------------------------------------------------------
# Controller: drive-and-stop
# ---------------------------------------------------------------

STOP_AND_GO = True
MOVING_TAG_NOISE_SCALE = 3.0    # tag std dev multiplier for tags fused while driving a hop
HOP_DIST = 0.50      # m driven between stops
STOP_SETTLE = 0.4    # s stopped before using tags, so detections taken while moving age out
STOP_LOOK = 1.0      # s stopped and using tags after that

# ---------------------------------------------------------------
# Wheel model 
# ---------------------------------------------------------------
WHEEL_MODEL = "ratio"
WHEEL_BASE = 0.127                  # m, real wheel base (no skid multiplier)

# (deadzone, slope): command = deadzone + |wheel speed| / slope
# starting values from old calibration (stage C + spin rate)
# WHEEL_DRIVE_LEFT = (0.064, 1.777)
# WHEEL_DRIVE_RIGHT = (0.063, 1.842)
# WHEEL_TURN_LEFT = (0.188, 0.848)
# WHEEL_TURN_RIGHT = (0.188, 0.848)

WHEEL_DRIVE_LEFT = (0.057, 2.115)
WHEEL_DRIVE_RIGHT = (0.057, 2.189)
WHEEL_TURN_LEFT = (0.170, 0.905)
WHEEL_TURN_RIGHT = (0.170, 0.905)

TURN_RATE = 1.1                    # rad/s, in-place turn speed (was ~2.1 with turn_cmd 0.35)
WHEEL_BASE_DRIVE = 0.55             # m, effective track width while driving (skid steer); HW2's ratio model used 0.


# ---------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------
ESTIMATOR = "ekf"
TAG_IDS = list(range(14))   # every id apriltag_ros publishes (tags_36h11.yaml: 0-13)

# ---------------------------------------------------------------
# Kalman estimator
# ---------------------------------------------------------------
EKF_P0_POS = 0.03               # m,   initial position std dev (how well you place the robot)
EKF_P0_YAW = math.radians(3.0)  # rad, initial yaw std dev

EKF_Q_YAW = 0.03                # rad / sqrt(s)  gyro noise      (measure: startup gyro samples)
EKF_Q_POS = 0.05                # m   / sqrt(s)  speed/slip error (measure: straight-line runs)
EKF_R_POS_BASE = 0.01           # m,   tag position std dev at range 0    (measure: tag_pose_monitor)
EKF_R_POS_PER_M = 0.02          # m per m of range

EKF_R_YAW_BASE = 0.02           # rad, tag yaw std dev at range 0
EKF_R_YAW_PER_M = 0.04          # rad per m of range
EKF_GATE = 9.21                 # chi-square threshold, 3 dof, 99%

EKF_Q_ALONG = 0.08              # m per sqrt(m driven), speed / start-stop error along the heading
EKF_Q_ACROSS = 0.06             # m per sqrt(m driven), sideways slip
EKF_Q_TURN = 0.03               # m per sqrt(rad turned), centre shift when turning in place
EKF_R_RANGE_BASE = 0.02         # m, tag range std dev at range 0
EKF_R_RANGE_PER_M = 0.03        # m per m of range
EKF_R_BEARING = math.radians(2.5)  # rad, tag bearing std dev (sideways error = range * this)
EKF_Q_YAW_PER_RAD = 0.12        # rad per sqrt(rad turned): gyro scale / skid error during turns

# ---------------------------------------------------------------
# SLAM: scanning and new landmarks
# ---------------------------------------------------------------
SCAN_STEP_DEG = 45.0                    # deg turned between stops when looking around
SCAN_AT_WAYPOINTS = False               # also look around at every waypoint (slow), not just the start
NEW_TAG_MAX_RANGE = 2.5                 # m, only create a landmark from a sighting this close
NEW_TAG_MAX_BEARING = math.radians(60)  # only create a landmark from a sighting this central

LOST_REJECTS = 2        # consecutive large rejections before re-localizing
LOST_JUMP = 0.30        # m, a rejection counts only if the tag disagreed by more than this