# warehouse_battery

Software battery counter and charging support for the smart warehouse robots (task A6).

## Config (single source of truth)
Both warehouse_battery and warehouse_brain read:
- config/battery.yaml (mirrors ai/configs/env_v3.yaml robots.battery):
  - max_capacity: 100.0
  - drain_per_cell: 0.5 (battery % per 1 m moved)
  - charge_per_second: 2.0 (battery % per second at charger)
  - low_threshold: 20.0 (go charge below this % when not carrying)
  - charge_until: 95.0 (leave charger at or above this %)

## What battery_node does
- Subscribes to /<robot>/true_pose (geometry_msgs/PoseStamped) for all robots in robots.yaml.
- Accumulates slow movement across poses (steps < min_move_m keep the previous anchor position) and updates the anchor without draining on teleports (> max_move_m).
- Charges robots within charger_radius_m (0.6 m) of a charger cell: (7.5, 1.5), (8.5, 1.5).
- Publishes /<robot>/battery (sensor_msgs/BatteryState, percentage in 0..1).
- Publishes optional RViz MarkerArray bars on /warehouse/battery_markers.
- Clamps at 0.0% (no shutdown at 0%, matching WarehouseEnvV3).

## Gazebo floating battery bars (off by default)
Per D15, Gazebo visual bars are disabled by default to avoid extra models and set_pose traffic:
- Default: gazebo_bars:=false
- Enable for demos: gazebo_bars:=true

## Integration with warehouse_brain
- brain_node subscribes to /<robot>/battery (defaults to 100% if battery_node is not running).
- Charges between two tasks (even when tasks are queued), never while carrying a box, matching WarehouseEnvV3._start_next_task.
- Charging robots can still receive new tasks.
- A failed drive to a charger is retried after RETRY_WAIT_S, at the other charger if it is free, without touching robot.tasks.
- Both RulePolicy and RLPolicy count remaining charging time (and the walk to the charger, also while a low robot waits for a free one) when choosing a robot.
- /warehouse/robots publishes the status charging while a robot charges.

## Run
Build (outside ~/rl_env):
```bash
cd ros2_ws && source /opt/ros/jazzy/setup.bash && colcon build --packages-select warehouse_interfaces warehouse_battery warehouse_brain
```

| Terminal | Command |
|---|---|
| 1 | ros2 launch warehouse_bringup warehouse_system.launch.py |
| 2 | ros2 run warehouse_battery battery_node |
| 3 | ros2 run warehouse_brain brain_node |

Fast charging demo (starts all 3 robots below 20%):
```bash
ros2 run warehouse_battery battery_node --ros-args -p start_battery:=15.0 -p charge_per_second:=6.0
```

Turn Gazebo floating bars ON (default is false):
```bash
ros2 run warehouse_battery battery_node --ros-args -p gazebo_bars:=true
```

Keep Gazebo floating bars OFF (explicit default):
```bash
ros2 run warehouse_battery battery_node --ros-args -p gazebo_bars:=false
```

## Tests
```bash
cd ros2_ws && source /opt/ros/jazzy/setup.bash && source install/setup.bash
cd src/warehouse_battery && python3 -m pytest test
cd ../warehouse_brain && python3 -m pytest test
```
