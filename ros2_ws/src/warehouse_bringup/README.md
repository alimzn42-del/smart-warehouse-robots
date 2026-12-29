# warehouse_bringup

Launch files and robot config of the simulation. In every terminal first:
```bash
cd ros2_ws && source /opt/ros/jazzy/setup.bash && source install/setup.bash
```

## One robot
| Terminal | Command |
|---|---|
| 1 | `ros2 launch warehouse_bringup warehouse_sim.launch.py` |
| 2, after the Gazebo window opens | `ros2 launch warehouse_bringup warehouse_nav.launch.py` (Nav2 + RViz) |

If you change `x_pose`, `y_pose` or `yaw` in terminal 1, pass the same values in terminal 2.

The three goals of B6 (poses from `warehouse_world/config/shelf_coords.yaml`):
```bash
# shelf_7_4
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose "{pose: {header: {frame_id: map}, pose: {position: {x: 6.5, y: 4.5}, orientation: {z: 0.0, w: 1.0}}}}"
# shelf_9_5
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose "{pose: {header: {frame_id: map}, pose: {position: {x: 8.5, y: 5.5}, orientation: {z: 0.0, w: 1.0}}}}"
# shelf_14_1
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose "{pose: {header: {frame_id: map}, pose: {position: {x: 14.5, y: 2.5}, orientation: {z: -0.7071, w: 0.7071}}}}"
```

## Three robots
Names and start poses: `config/robots.yaml`.

| Terminal | Command |
|---|---|
| 1 | `ros2 launch warehouse_bringup warehouse_multi_sim.launch.py` |
| 2, after the Gazebo window opens | `ros2 launch warehouse_bringup warehouse_multi_nav.launch.py` (about one minute) |
| 3, optional | `ros2 launch warehouse_bringup warehouse_rviz.launch.py robot:=robot2` |

Add `gui:=false` to the first command to run without the Gazebo window.
Add `robot_count:=N` to both commands to use only the first N robots of `robots.yaml`.

All in one command, with the grasp node, for the central brain (`warehouse_brain/README.md`):
`ros2 launch warehouse_bringup warehouse_system.launch.py`

On WSL a lost service reply can leave one robot without Nav2; it then stands still for the whole run.
This script starts the same programs, checks every Nav2 and starts it again if it is not active:
`scripts/sim/start_warehouse.sh` from the repo root (add `gui:=false` for no window). Start the brain
when it says `ALL READY`. The battery node is not included (`warehouse_battery/README.md`).

Goals go to `/robotN/navigate_to_pose`, with the same message as above.
