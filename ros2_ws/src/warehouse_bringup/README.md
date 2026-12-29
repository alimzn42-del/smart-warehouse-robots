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

## Keepout zones (A7)
- Keepout mask generated from `shared/layout_spec.yaml` (cell `(14, 4)` -> `14.0-15.0 m x 4.0-5.0 m`):
  - `ros2_ws/src/warehouse_world/maps/keepout_mask.pgm` (`319x162`, `400` blocked pixels, aligned with `map.yaml`)
  - `ros2_ws/src/warehouse_world/maps/keepout_mask.yaml`
- Shared Nav2 servers launched by `warehouse_keepout.launch.py` (included once in `warehouse_multi_nav.launch.py` when `keepout:=true`, and in `warehouse_nav.launch.py` when `keepout:=true` and the namespace is empty):
  - `filter_mask_server` (`/keepout_filter_mask`)
  - `costmap_filter_info_server` (`/costmap_filter_info`)
  - `lifecycle_manager_costmap_filters`
- `warehouse_nav.launch.py` enables `nav2_costmap_2d::KeepoutFilter` on both global and local costmaps (toggle with `keepout:=true/false`).
- A second inflation layer (`keepout_inflation`, radius `0.45 m`) runs after the filter in both costmaps. It keeps the robot body (radius `0.22 m`) out of the zone. Do not grow the mask instead: with 0.20 m of padding and no inflation the robot got stuck at the corner of the zone on 1 of 12 trips.
- Measured in Gazebo with one robot, 10 trips between the door `(15.5, 5.5)`, `shelf_14_1` and `(12.5, 3.5)`: 10 of 10 reached, robot centre never closer than `0.41 m` to the cell.
- If the mask server fails to start, Nav2 still activates without enforcing the keepout zone — check the Nav2 log for `ERROR: Failed to bring up all requested nodes` or `Filter mask was not received`.
- Regenerate and check the mask (compares every pixel against the layout spec):
```bash
python3 ros2_ws/src/warehouse_world/tools/generate_keepout_mask.py
python3 ros2_ws/src/warehouse_world/tools/check_keepout_mask.py
```
- Verify live (with sim + Nav2 running):
  - Global costmap check: `keepout (14.5, 4.5)` cost = `100`, `free (12.5, 3.5)` cost = `0`.
  - Send goal to `shelf_14_1` `(14.5, 2.5)` then delivery door `(15.5, 5.5)`:
```bash
ros2 action send_goal /robot1/navigate_to_pose nav2_msgs/action/NavigateToPose "{pose: {header: {frame_id: 'map'}, pose: {position: {x: 14.5, y: 2.5, z: 0.0}, orientation: {w: 1.0}}}}"
ros2 action send_goal /robot1/navigate_to_pose nav2_msgs/action/NavigateToPose "{pose: {header: {frame_id: 'map'}, pose: {position: {x: 15.5, y: 5.5, z: 0.0}, orientation: {w: 1.0}}}}"
```
