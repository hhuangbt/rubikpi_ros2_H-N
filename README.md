CSE276a 
Hao Huang, Nishanth Allam

## HW4 — `waypoint_follower` colcon package (path planning)

Build from root:
```bash
cd ~/rubikpi_ros2_H-N
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select robot_control waypoint_follower
```

Run each command below in separate terminals, once you have placed the robot at the start pose given in `core/world_map.py`. By default it is at 1.5 ft x 1.5 ft from (0,0).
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

To switch planners, set `REPRESENTATION` in `core/config.py` to `"voronoi"` (max safety) or
`"visibility"` (min distance).

For coverage (HW5), `main()` calls `plan_coverage()`. To switch coverage patterns, set `FILLER` in
`core/config.py` to `"lawnmower"`, `"spiral"`, or `"trilobite"`; `LANE_WIDTH` sets the spacing between passes.

## Code layout

Our main code is in `src/waypoint_follower/waypoint_follower/`:

| Module | Files | What it does |
|---|---|---|
| top level | `waypoint_follower.py`, `calibrate.py`, `plot_plan.py` | Main node (`ros2 run waypoint_follower follower`): plans the path, drives the waypoints, writes the logs. Calibration tests. Plotting a planned path and the driven path |
| `core/` | `config.py`, `world_map.py`, `kinematics.py` | Tunable settings (planner choice, speeds, tolerances, EKF noise, tag limits), the known map (arena, obstacle, tags, robot radius, start and goal), and the wheel models |
| `path_planning/` | `representation.py`, `search.py`, `arena_filling.py` | Configuration space and the Voronoi / visibility graphs; A* search and turning the path into smoothed waypoints; coverage paths over the free area (lawnmower, inward spiral, edge lap + random bounces) |
| `control/` | `trajectories.py`, `drive.py` | Motion (turning in place, driving to a waypoint, stop-and-go, look-around scans) and publishing motor commands |
| `estimation/` | `localization.py`, `tag_localization.py`, `filters.py`, `filter_classes/ekf.py`, `filter_classes/ekf_slam.py` | Pose prediction from the gyro and dead reckoning, turning AprilTag detections into measurements, and the estimators: known-map EKF and EKF-SLAM, picked by `ESTIMATOR` in `config.py` |

## Outputs

Each run writes these files to the folder it is launched from:
- `hw4_<representation>_<time>_waypoints.csv`: planned waypoints (`x, y, theta`, meters and radians)
- `hw4_<representation>_<time>_graph.json`: representation graph (nodes and edges)
- `hw5_<filler>_<time>_waypoints.csv`: planned coverage waypoints (`x, y, theta`, meters and radians)
- `hw2_trajectory_<time>.csv`: estimated robot pose over time