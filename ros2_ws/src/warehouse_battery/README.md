# warehouse_battery

Software battery counter and charging indicator for the smart warehouse robots (task A6).

## What it does
- Subscribes to /<robot>/true_pose (geometry_msgs/PoseStamped) for all robots in robots.yaml.
- Drains battery by distance moved (drain_per_cell per meter; ignores jitter < 0.01 m and teleports > 2.0 m).
- Charges robots within charger_radius_m (0.6 m) of a charger cell: (7.5, 1.5), (8.5, 1.5).
- Publishes /<robot>/battery (sensor_msgs/BatteryState, percentage in 0..1).
- Draws floating 5-segment progress bars in Gazebo Harmonic (red -> orange -> green, cyan dot when charging) via /world/warehouse/create and /world/warehouse/set_pose.
- Also publishes optional RViz MarkerArray bars on /warehouse/battery_markers.
- Matches ai/configs/env_v3.yaml defaults (max_capacity 100.0, drain_per_cell 0.5, charge_per_second 2.0, low_threshold 20.0, charge_until 95.0).
- Clamps at 0.0% (no shutdown at 0%, matching WarehouseEnvV3 so robots cannot deadlock the warehouse).

## Integration with warehouse_brain
- brain_node subscribes to /<robot>/battery (defaults to 100% if battery_node is not running).
- When battery < low_threshold and the robot is not carrying a box, it locks a free charger cell and holds until battery >= charge_until.
- Passes live battery fractions into rl_policy.py instead of the 1.0 placeholder.

## Run
Build (outside ~/rl_env):
```bash
cd ros2_ws && source /opt/ros/jazzy/setup.bash && colcon build --packages-select warehouse_battery warehouse_brain
```

- Terminal 1: ros2 launch warehouse_bringup warehouse_system.launch.py
- Terminal 2: ros2 run warehouse_battery battery_node
- Terminal 3: ros2 run warehouse_brain brain_node

Fast charging demo (starts all 3 robots below 20%):
```bash
ros2 run warehouse_battery battery_node --ros-args -p start_battery:=15.0 -p charge_per_second:=6.0
```

Disable Gazebo bars (minimal load / headless):
```bash
ros2 run warehouse_battery battery_node --ros-args -p gazebo_bars:=false
```

## Tests
```bash
cd ros2_ws/src/warehouse_battery && python3 -m pytest test
cd ros2_ws/src/warehouse_brain && python3 -m pytest test
```
