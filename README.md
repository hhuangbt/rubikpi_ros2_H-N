CSE276a 
Hao Huang, Nishanth Allam

## HW1 — `waypoint_follower` colcon package

Build from root:
```bash
cd ~/rubikpi_ros2_H-N
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select robot_control waypoint_follower
```

Run each command below in two separate terminals (run `source install/setup.bash` first in each):
```bash
ros2 run robot_control motor_controller_node

ros2 run waypoint_follower follower
```

Waypoints are read from `src/waypoint_follower/waypoint_follower/waypoints/waypoints.txt`