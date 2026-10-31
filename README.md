CSE276a 
Hao Huang, Nishanth Allam

## HW1 — `waypoint_follower` colcon package

Build from root:
```bash
cd ~/rubikpi_ros2_H-N
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select robot_control waypoint_follower
```

Run each command below in separate terminals:
```bash
ros2 launch robot_vision_camera robot_vision_camera.launch.py

ros2 run apriltag_ros apriltag_node --ros-args \
  -r __node:=apriltag \
  -r image_rect:=/camera/image_raw \
  -r camera_info:=/camera/camera_info \
  --params-file /home/ubuntu/rubikpi_ros2_H-N/rubikpi_ros2/apriltag_ros/cfg/tags_36h11.yaml

ros2 run robot_control motor_control

source install/setup.bash
ros2 run waypoint_follower follower
```

Waypoints are read from `src/waypoint_follower/waypoint_follower/waypoints/hw2_waypoints.txt`