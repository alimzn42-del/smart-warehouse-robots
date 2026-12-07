# M2 - Nav2 concepts (odom frame, odom -> base_link, Nav2 as a black box)

Measured on the running TurtleBot 4 depot sim (ROS 2 Jazzy, Gazebo Harmonic), 2026-12-07.
Started with `scripts/sim/start_tb4_depot_sim.sh` (sim -> localization -> initial pose -> Nav2;
manual steps and why in [M2_tb4_sim_fix_notes.md](M2_tb4_sim_fix_notes.md)).

Graph: [labeled rqt_graph (SVG)](M2_rqt_graph_labeled.svg) / [PNG](M2_rqt_graph_labeled.png),
made from the unmodified export [M2_rqt_graph.dot](M2_rqt_graph.dot).
Labeled source: [M2_rqt_graph_labeled.dot](M2_rqt_graph_labeled.dot); re-render from `docs/tasks/` with
`dot -Tsvg M2_rqt_graph_labeled.dot -o M2_rqt_graph_labeled.svg` and
`dot -Tpng -Gdpi=110 M2_rqt_graph_labeled.dot -o M2_rqt_graph_labeled.png`.

## 1. Frames
- `odom`: pose from wheel odometry. It is smooth and continuous (no jumps), but it drifts over time.
- `map -> odom`: the AMCL correction. AMCL matches `/scan` to `/map` and publishes the offset that
  cancels the odometry drift. This transform can jump a little when AMCL corrects.
- `map -> base_link = map -> odom + odom -> base_link` (TF chains the two transforms).
  Nav2 uses `map` for global planning and `odom` for local control, so the local controller
  stays smooth while the global position stays correct.

## 2. Who publishes `odom -> base_link`
**Only `diffdrive_controller`.**

| Evidence | Command | Result |
|---|---|---|
| TF from odometry enabled | `ros2 param get /diffdrive_controller enable_odom_tf` | `True` (also `publish_rate 62.0`, `odom_frame_id odom`, `base_frame_id base_link`) |
| Rate of `odom -> base_link` on `/tf` | `python3 scripts/sim/tf_rates.py 12` | 62.0 Hz (sim time), 0 duplicate stamps. One source at `publish_rate`; a second publisher would raise the rate or repeat stamps |

`odom_base_tf_bridge` is **registered** as a `/tf` publisher, but it **sends nothing**:

| Evidence | Command / file | Result |
|---|---|---|
| What it bridges | process args; `irobot_create_gz_bringup/launch/create3_ros_gz_bridge.launch.py:93-107` | Gazebo `/model/turtlebot4/tf` (gz.msgs.Pose_V) -> ROS `/tf`. Comment in the file: "odom to base_link transform bridge" |
| Gazebo source of that topic | `gz topic -i -t /model/turtlebot4/tf` | "No publishers"; only the bridge subscribes |
| Messages on that topic | `gz topic -e -t /model/turtlebot4/tf` for 15 s | 0 messages |
| Why | `irobot_create_description/urdf/create3.urdf.xacro:285-293` | For Gazebo (`ignition`) the robot has only a `PosePublisher` (topic `/model/turtlebot4/pose`). There is no plugin that publishes `/model/turtlebot4/tf` |

Result: there are not two publishers of `odom -> base_link` today. The bridge is unused in this Gazebo
setup; it would start publishing a second `odom -> base_link` if a Gazebo plugin publishing
`/model/turtlebot4/tf` were added.

Other `/tf` and `/tf_static` publishers (frames from `python3 scripts/sim/tf_rates.py 12`,
publisher nodes from `ros2 topic info -v /tf` and `/tf_static`):

| Node | Transform |
|---|---|
| `amcl` | `/tf`: `map -> odom` (after the initial pose) |
| `robot_state_publisher` | `/tf`: `base_link -> wheel_drop_*`, `wheel_drop_* -> *_wheel`; `/tf_static`: fixed robot links |
| `dock_state_publisher` | `/tf_static`: `std_dock_link -> buoys, halo_link` |
| `tf_odom_std_dock_link_publisher` | `/tf_static`: `odom -> std_dock_link` |
| `rplidar_stf` | `/tf_static`: `rplidar_link -> turtlebot4/rplidar_link/rplidar` |
| `camera_stf` | `/tf_static`: `oakd_rgb_camera_optical_frame -> turtlebot4/oakd_rgb_camera_frame/rgbd_camera` |

## 3. Nav2 as a black box (D13)
**Inputs**
- TF: `map -> odom` (AMCL) and `odom -> base_link` (diffdrive_controller).
- Goal: `navigate_to_pose` action (`navigate_through_poses` for several poses), served by `bt_navigator`.
- `/map` from map_server, published with `transient_local` durability: a subscriber that starts later
  still gets the last map. `/scan` (local_costmap, global_costmap, collision_monitor, amcl).
- `/odom` (controller_server, bt_navigator).

**Outputs**
- `/cmd_vel` = `controller_server -> /cmd_vel_nav -> velocity_smoother -> /cmd_vel_smoothed -> collision_monitor -> /cmd_vel`.
  On the robot: `/cmd_vel -> motion_control -> /diffdrive_controller/cmd_vel -> diffdrive_controller`.
- Action feedback (e.g. distance remaining) and result (succeeded / aborted / canceled).

**Key params**, read from the running nodes with `ros2 param get`. Source file:
`turtlebot4_navigation/config/nav2.yaml` (default `params_file` of `nav2.launch.py`).

| Param | Global costmap | Local costmap |
|---|---|---|
| `global_frame` | `map` | `odom` (rolling window) |
| `footprint` (used) | octagon, radius 0.189 m | same |
| `robot_radius` | 0.1 (Nav2 default, **ignored** because `footprint` is set) | same |
| `inflation_layer.inflation_radius` | 0.45 m | 0.45 m |
| `inflation_layer.cost_scaling_factor` | 4.0 | 4.0 |

| Param | Value |
|---|---|
| `controller_server` `general_goal_checker.xy_goal_tolerance` | 0.25 m |
| `controller_server` `general_goal_checker.yaw_goal_tolerance` | 0.25 rad |
| Controller plugin (`FollowPath`) | `nav2_mppi_controller::MPPIController` |
| Planner plugin (`GridBased`) | `nav2_navfn_planner::NavfnPlanner` |
| `bt_navigator` `global_frame` / `robot_base_frame` | `map` / `base_link` |
| `amcl` `global_frame_id` / `odom_frame_id` / `base_frame_id` / `scan_topic` | `map` / `odom` / `base_link` / `scan` |

## 4. Open issues for B5 / M11
1. **TF publisher (section 2):** `odom_base_tf_bridge` publishes nothing today. If a Gazebo plugin that
   publishes `/model/<robot>/tf` is added, check that only one node publishes `odom -> base_link` per robot.
   **How TurtleBot 4 does multiple robots:** each robot gets a namespace, and its TF goes on a namespaced
   topic (`/<ns>/tf`, `/<ns>/tf_static`). Frame names stay the same (`map`, `odom`, `base_link`); there is
   no frame prefix. So there are 3 separate TF trees, one per robot. Sources (under `/opt/ros/jazzy/share/`):
   - `turtlebot4_gz_bringup/launch/turtlebot4_spawn.launch.py:128` `PushRosNamespace(namespace)`, and
     `:214-215`, `:233-234` remap `/tf` -> `tf`, `/tf_static` -> `tf_static` (relative, so `/<ns>/tf`).
   - `turtlebot4_navigation/launch/localization.launch.py:57` and `nav2.launch.py:64` push the same namespace;
     `nav2_bringup/launch/localization_launch.py:55` and `navigation_launch.py:62` remap `/tf` -> `tf`.
   - `turtlebot4_navigation/launch/slam.launch.py:89-90` `SetRemap('/tf', namespace + '/tf')`.
   - No `frame_prefix` in `turtlebot4_spawn.launch.py`; `irobot_create_control/config/control.yaml:31-32`
     uses plain `odom_frame_id: odom`, `base_frame_id: base_link`.
   Consequence for B5/M11: anything that reads TF (RViz, any node we write) must subscribe to the robot's
   `/<ns>/tf`; a single global `/tf` would mix three `odom -> base_link` transforms with the same names.
2. **Startup overload on WSL:** starting all nodes at once can drop a lifecycle service reply,
   so localization or Nav2 never becomes active (see [M2_tb4_sim_fix_notes.md](M2_tb4_sim_fix_notes.md)).
   With 3 robots there will be roughly 3x more ROS processes (each robot has its own bridges, controllers,
   localization and Nav2; Gazebo is shared), so this will be worse. Estimate, not measured.
   Use a staggered start (robot by robot, then localization, then Nav2), as in `scripts/sim/start_tb4_depot_sim.sh`.

## How the numbers were measured
- Params: `ros2 param get <node> <param>` on the running sim.
- TF rates: `python3 scripts/sim/tf_rates.py 12` (subscribes to `/tf` and `/tf_static` for 12 s, counts
  transforms per (parent, child), rate = (unique stamps - 1) / stamp span in sim time). Two runs on
  2026-12-07: sim run started 00:55 (an earlier copy of the same code) and 01:48 (this script), both 62.0 Hz with 0 duplicate stamps for `odom -> base_link`.
- Gazebo side of the bridge: `gz topic -i -t /model/turtlebot4/tf` and `gz topic -e -t /model/turtlebot4/tf`
  for 15 s (two runs, 0 messages both times).
- Topic endpoints: `ros2 topic info -v` on `/tf`, `/tf_static`, `/cmd_vel`, `/diffdrive_controller/cmd_vel`,
  `/scan`, `/odom`, `/plan`.
- Graph check: all 48 edges of the rqt export (without `transform_listener_impl_*`) are in the
  labeled graph; 2 dashed edges were added (`/cmd_vel -> motion_control`,
  `motion_control -> /diffdrive_controller/cmd_vel`), both verified with `ros2 topic info -v`.
