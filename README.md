CSE276a 
Hao Huang, Nishanth Allam

## HW1 — `waypoint_follower` colcon package

Build from root:
```bash
cd ~/rubikpi_ros2_H-N
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select robot_control waypoint_follower
```

Run each command below in separate terminals, once you have set up an 8ftx8ft arena
and positioned the robot where you want to begin the traversal from.
```bash
ros2 launch robot_vision_camera robot_vision_camera.launch.py image_rectify:=true

ros2 run apriltag_ros apriltag_node --ros-args \
  -r __node:=apriltag \
  -r image_rect:=/camera/image_raw \
  -r camera_info:=/camera/camera_info \
  --params-file /home/ubuntu/rubikpi_ros2_H-N/rubikpi_ros2/apriltag_ros/cfg/tags_36h11.yaml

ros2 run robot_control motor_control

source install/setup.bash
ros2 run waypoint_follower follower
```

## Code layout

Our main code is in `src/waypoint_follower/waypoint_follower/`:

| Path | What it does |
|---|---|
| `waypoint_follower.py` | Main node (`ros2 run waypoint_follower follower`): reads the waypoint file, runs the laps, writes the logs |
| `core/config.py` | All tunable settings: speeds, tolerances, EKF noise, tag limits, wheel model |
| `core/kinematics.py` | Wheel models: converting body speed to motor commands and back |
| `control/trajectories.py` | Motion: turning in place, driving to a waypoint, stop-and-go, look-around scans |
| `control/drive.py` | Publishing motor commands, command smoothing |
| `estimation/localization.py` | Pose bookkeeping: gyro and dead-reckoning prediction, passing tag sightings to the estimator |
| `estimation/tag_localization.py` | Turns AprilTag detections into measurements (tag position relative to the robot) |
| `estimation/filter_classes/ekf_slam.py` | EKF-SLAM estimator (FilterPy): state, landmarks, updates |
| `estimation/filters.py` | Picks the estimator named by `ESTIMATOR` in `config.py` |
| `calibrate.py` | Calibration tests (gyro, spins, straight drives, tag accuracy, wheel fit) |
| `waypoints/` | Waypoint files (`x, y, theta` per line; x and y in feet, theta in radians) |

To run a different path, change the file name in `main()` of `waypoint_follower.py`.

## Outputs

Each run writes two CSVs to the folder it is launched from:
- `hw2_trajectory_<time>.csv`: estimated robot pose over time
- `hw3_landmarks_<time>.csv`: landmark map (position and covariance per tag), saved after each lap