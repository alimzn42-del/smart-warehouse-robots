# M2 - TurtleBot 4 simulation fix notes (2026-12-06)

Machine: WSL2, Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, RMW = rmw_fastrtps_cpp (Fast DDS 2.14.7).

## Symptoms
- AMCL: `Message Filter dropping message: frame 'turtlebot4/rplidar_link/rplidar' ... queue is full`.
- `tf2_echo odom base_link`: "not part of the same tree"; `tf2_echo map odom`: "map" does not exist.
- `ros2 param dump /diffdrive_controller`: "Node not found".
- `ros2 node list`, `ros2 daemon stop` (and sometimes `--no-daemon`) hang.

## Root cause
Stale Fast DDS shared-memory (SHM) files in `/dev/shm`, plus a wedged ros2 daemon.

1. Each sim run was stopped with Ctrl-C. Several nodes (gazebo, spawner, parameter_bridge,
   lifecycle_manager, ...) do not exit within the launch timeout, so `ros2 launch`
   escalates to SIGKILL. Killed processes never remove their Fast DDS SHM files
   (`/dev/shm/fastrtps_*`, `fastrtps_portNNNN`, `sem.fastrtps_portNNNN_mutex`).
   After the runs at 23:08, 23:18 and 23:33 there were about 260 such files.
   `fastdds shm clean` only recognised one of them as a zombie.
2. New nodes reuse these port numbers. Discovery still works over UDP, but the
   SHM data path between some pairs of processes is broken. Requests and responses
   between those pairs are lost, so the waiting side blocks forever.
   - In the failing run, the `joint_state_broadcaster` spawner never finished.
     The `diffdrive_controller` spawner is started only after it exits (OnProcessExit),
     so `diffdrive_controller` was never loaded.
     `diffdrive_controller` is the only publisher of `odom -> base_link` (`enable_odom_tf: true`),
     so the TF tree was split, AMCL could not place the laser frame in `odom`,
     its message-filter queue filled, and `map -> odom` was never published.
   - In a reproduction run (before cleanup), the controllers came up, but
     `lifecycle_manager_navigation` waited forever for `behavior_server/get_state`.
     A fresh process could see that service, so the node was alive:
     only that pair of processes could not talk.
3. The ros2 daemon (started during a broken run) was wedged inside the DDS layer.
   Its XML-RPC socket (127.0.0.1:11511) had 4 unanswered connections queued.
   Every daemon-based CLI command, including `ros2 daemon stop`, blocked.

The apt upgrade did not break any package. All ros2_control, Fast DDS and rmw
versions are consistent, `dpkg --audit` is clean, and the launch files and
`control.yaml` are unchanged.

## Fix (no files changed, no sudo, nothing under /opt/ros touched)
With the simulation fully stopped:

```bash
pkill -f 'gz sim'                         # leftover Gazebo server/gui after Ctrl-C
pkill -f 'ros2cli.daemon.daemonize'       # wedged ros2 daemon (it restarts on demand)
fastdds shm clean                         # official cleaner (removed only 1 here)
# confirm no ROS/Gazebo process is running, then remove the orphaned SHM files:
ps -eo cmd | grep -E '/opt/ros/jazzy|gz sim' | grep -v grep   # must print nothing
find /dev/shm -maxdepth 1 -user "$(id -u)" \( -name 'fastrtps_*' -o -name 'sem.fastrtps_*' \) -delete
```

Then launch normally (unchanged command) and set the initial pose (RViz "2D Pose Estimate").

Re-do the cleanup before the next launch whenever a run was killed (launch log shows
"escalating to SIGKILL", or `/dev/shm` contains `fastrtps_*` files while nothing runs).
A possible permanent prevention is to disable SHM for the sim:
`export FASTDDS_BUILTIN_TRANSPORTS=UDPv4` before launching. It was NOT applied or tested here.

## Verification (run on 2026-12-06 after the fix)

```bash
ros2 run tf2_ros tf2_echo odom base_link      # Translation [-0.000, -0.000, 0.000]
ros2 run tf2_ros tf2_echo map odom            # Translation [-0.009, 0.010, 0.000]
ros2 param get /diffdrive_controller enable_odom_tf          # True
ros2 service call /lifecycle_manager_navigation/is_active std_srvs/srv/Trigger    # success=True
ros2 service call /lifecycle_manager_localization/is_active std_srvs/srv/Trigger  # success=True
ros2 node list | wc -l                        # 71 nodes, returns in ~2 s (daemon OK)
```

- Launch log: both spawners print "Configured and activated", and
  `lifecycle_manager_navigation` prints "Managed nodes are active" without pressing Startup (D14).
  `is_active == True` is what the RViz Nav2 panel shows as "Navigation: active".
- AMCL drops: some during startup and for about 25 s after the initial pose; then 0 new
  "Message Filter dropping" lines in a 30 s window
  (counted with `grep -c 'Message Filter dropping'` on the launch output, before and after).

## Update 2026-12-07: second failure and the real fix
After a WSL restart (clean /dev/shm) the one-shot launch failed again: no map in RViz.
`amcl` log: `failed to send response to /amcl/change_state (timeout): client will not receive response`.
The reply to the lifecycle manager was dropped, so `lifecycle_manager_localization` waited forever at
"Configuring amcl". `map_server` was never activated (no /map), and after 150 s `planner_server` failed
(no map -> base_link), so Nav2 aborted.

Corrected root cause: starting ~70 ROS processes at once (`nav2:=true localization:=true`) overloads
Fast DDS discovery on WSL (load ~9.5 at startup). A service server that has not yet discovered the caller's
reply reader drops the reply. The Nav2 lifecycle manager and the controller spawner never retry, so a
single lost reply blocks bringup. Stale SHM files (first part of this note) make it worse but are not the
only trigger.

Fix: staggered start with `~/tb4_sim/start_tb4_sim.sh` (outside the repo; installed launch files only):
1. sim + RViz (`nav2:=false localization:=false rviz:=true`), wait for diffdrive_controller active;
2. `turtlebot4_navigation localization.launch.py map:=<depot.yaml> use_sim_time:=true`, wait for
   "Managed nodes are active" (retried up to 3x);
3. wait for the initial pose (RViz 2D Pose Estimate) -> map -> odom;
4. `turtlebot4_navigation nav2.launch.py use_sim_time:=true`, wait for "Managed nodes are active" (retried).
Ctrl-C in the script stops all launches, Gazebo and the ros2 daemon, and removes orphaned SHM files.

Verified 2026-12-07 (one run): sim up 12 s, localization 4 s, Nav2 11 s after the pose, no retries needed;
/map published 755x380 @ 0.04 m and RViz subscribed; tf2_echo odom base_link and map odom print
transforms; both lifecycle managers `is_active` -> success=True; 0 AMCL drops in 30 s; 0 dropped replies;
`ros2 node list` -> 71 nodes.
