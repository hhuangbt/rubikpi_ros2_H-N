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

Waypoints are read from `src/waypoint_follower/waypoint_follower/waypoints/hw3_square.txt`.