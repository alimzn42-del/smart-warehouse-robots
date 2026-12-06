# M2 - Nav2 concepts (odom frame, odom -> base_link, Nav2 as a black box)

Measured on the running TurtleBot 4 depot sim (ROS 2 Jazzy, Gazebo Harmonic), 2026-12-07.
Started with `~/tb4_sim/start_tb4_sim.sh` (sim -> localization -> Nav2; see
[M2_tb4_sim_fix_notes.md](M2_tb4_sim_fix_notes.md)).

Graph: [labeled rqt_graph (SVG)](M2_rqt_graph_labeled.svg) / [PNG](M2_rqt_graph_labeled.png),
made from the unmodified export [M2_rqt_graph.dot](M2_rqt_graph.dot).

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
| Rate of `odom -> base_link` on `/tf` | 12 s subscription to `/tf`, unique header stamps | 62.0 Hz (sim time), 0 duplicate stamps = one source at `publish_rate` |

`odom_base_tf_bridge` is **registered** as a `/tf` publisher, but it **sends nothing**:

| Evidence | Command / file | Result |
|---|---|---|
| What it bridges | process args; `irobot_create_gz_bringup/launch/create3_ros_gz_bridge.launch.py:93-107` | Gazebo `/model/turtlebot4/tf` (gz.msgs.Pose_V) -> ROS `/tf`. Comment in the file: "odom to base_link transform bridge" |
| Gazebo source of that topic | `gz topic -i -t /model/turtlebot4/tf` | "No publishers"; only the bridge subscribes |
| Messages on that topic | `gz topic -e -t /model/turtlebot4/tf` for 15 s | 0 messages |
| Why | `irobot_create_description/urdf/create3.urdf.xacro:285-293` | For Gazebo (`ignition`) the robot has only a `PosePublisher` (topic `/model/turtlebot4/pose`). There is no plugin that publishes `/model/turtlebot4/tf` |

Result: there are not two publishers of `odom -> base_link` today. The bridge is a leftover that would
start publishing a second `odom -> base_link` if a Gazebo odometry/TF plugin were added later.

Other `/tf` and `/tf_static` publishers (frames seen in a 12 s capture):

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
- `/map` (map_server, latched) and `/scan` (costmaps, collision_monitor, AMCL).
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
1. **TF publisher (section 2):** `odom_base_tf_bridge` publishes nothing today. If a Gazebo TF/odometry
   plugin is added (or for multi-robot namespacing), check that only one node publishes `odom -> base_link`.
   With 3 robots, each robot needs its own namespaced frames (`robotN/odom`, `robotN/base_link`).
2. **Startup overload on WSL:** starting all nodes at once can drop a lifecycle service reply,
   so localization or Nav2 never becomes active (see [M2_tb4_sim_fix_notes.md](M2_tb4_sim_fix_notes.md)).
   With 3 robots there are about 3x more DDS participants, so this will be worse.
   Use a staggered start (robot by robot, then localization, then Nav2).

## How the numbers were measured
- Params: `ros2 param get <node> <param>` on the running sim.
- TF rates: subscribe to `/tf` and `/tf_static` for 12 s, count transforms per (parent, child),
  rate = (unique stamps - 1) / stamp span (sim time). One run.
- Topic endpoints: `ros2 topic info -v /tf`, `/tf_static`, `/cmd_vel`, `/diffdrive_controller/cmd_vel`.
- Graph check: all 48 edges of the rqt export (without `transform_listener_impl_*`) are in the
  labeled graph; 2 dashed edges were added (`/cmd_vel -> motion_control`,
  `motion_control -> /diffdrive_controller/cmd_vel`), both verified with `ros2 topic info -v`.
