# M2 - TurtleBot 4 depot simulation: startup failures and fix (2026-12-06 / 2026-12-07)

Machine: WSL2, Ubuntu 24.04, 16 logical CPUs, ROS 2 Jazzy, Gazebo Harmonic,
RMW = rmw_fastrtps_cpp 8.4.5 (Fast DDS 2.14.7).

## Symptoms
Seen with the one-shot launch:
`ros2 launch turtlebot4_gz_bringup turtlebot4_gz.launch.py world:=depot nav2:=true localization:=true slam:=false rviz:=true map:=<depot.yaml>`

- AMCL: `Message Filter dropping message: frame 'turtlebot4/rplidar_link/rplidar' ... queue is full`.
- `tf2_echo odom base_link`: "not part of the same tree"; `tf2_echo map odom`: "map" does not exist.
- `ros2 param dump /diffdrive_controller`: "Node not found".
- No map in RViz; Nav2 never reaches "Navigation: active".
- `ros2 node list` and `ros2 daemon stop` hang.

## Root cause
Starting all ~70 ROS processes at once overloads Fast DDS discovery on WSL.
The 1-minute load average was 9.5 three minutes after boot, during startup (`uptime`, 16 CPUs).
A service server that has not yet discovered the caller's reply reader drops the reply.
The server logs, for example (amcl, 2026-12-07):

    failed to send response to /amcl/change_state (timeout): client will not receive response,
    at ./src/rmw_response.cpp:153

The Nav2 lifecycle managers and the ros2_control spawner send each request once and never retry.
So one lost reply blocks the whole bringup. Which request is lost changes from run to run:

| Run | Blocked request | Consequence |
|---|---|---|
| 2026-12-06, one-shot launch | `joint_state_broadcaster` spawner never finished | The `diffdrive_controller` spawner starts only after it exits (OnProcessExit), so `diffdrive_controller` never loaded. It is the only publisher of `odom -> base_link` (`enable_odom_tf: true`), so the TF tree was split, AMCL could not place the laser frame and its queue filled, and `map -> odom` was never published |
| 2026-12-06, one-shot launch | `lifecycle_manager_navigation` waited for `behavior_server/get_state` | Nav2 not active. A fresh process could see the service, so the node was alive |
| 2026-12-07, one-shot launch, after a WSL restart | amcl `change_state` reply dropped (log above) | `lifecycle_manager_localization` stuck at "Configuring amcl": `map_server` never activated, no `/map` in RViz. 148 s later `planner_server` activation failed (no `map -> base_link`) and Nav2 aborted bringup |
| 2026-12-07, staggered script | localization try 1 not active after 90 s | The script restarted the stage; try 2 was active after 4 s |

Contributing factors:
- **Stale Fast DDS shared-memory (SHM) files.** When a run is stopped with Ctrl-C, several nodes
  do not exit within the launch timeout, and `ros2 launch` escalates to SIGKILL (launch log:
  "escalating to SIGKILL"). Killed processes leave their files in `/dev/shm`
  (`fastrtps_*`, `fastrtps_portNNNN`, `sem.fastrtps_portNNNN_mutex`). After three killed runs there
  were 262 entries (`ls /dev/shm | wc -l`). `fastdds shm clean` removed only 1 of them.
  They make the problem worse, but they are not the only trigger: the 2026-12-07 failure happened
  with an empty `/dev/shm` right after a WSL restart.
- **Wedged ros2 daemon.** The daemon started during a broken run stopped answering. Its XML-RPC socket
  (127.0.0.1:11511, `ss -ltnp`) had 4 unanswered connections queued, so every daemon-based
  `ros2` command, including `ros2 daemon stop`, blocked.

Ruled out: the apt upgrade. All ros2_control, Fast DDS and rmw versions are consistent
(`dpkg -l`), `dpkg --audit` is clean, and the launch files and `control.yaml` are unchanged.

## Fix: staggered start
Start the stages one after another instead of all at once. Nothing is installed or changed;
only the installed TurtleBot 4 launch files and arguments are used.

### With the script (recommended)
```bash
scripts/sim/start_tb4_depot_sim.sh       # from the repo root (works from any folder)
```
It refuses to start while ROS/Gazebo processes run, removes stale SHM files, and runs the 4 stages below.
The localization and Nav2 stages are restarted (up to 3 tries) if they are not active in time.
When it prints `>>> Set the initial pose in RViz now`, use "2D Pose Estimate" in RViz.
Wait for `ALL UP: Navigation is active`. Do not press Startup (D14).
Ctrl-C stops everything the script started (each launch runs in its own session), stops the ros2
daemon, and removes the SHM files. Logs: `~/.ros/log/tb4_sim/<date-time>/`.

### By hand (same 4 stages)
Each stage in its own terminal, after `source /opt/ros/jazzy/setup.bash`.

1. **Simulation + RViz:**
   ```bash
   ros2 launch turtlebot4_gz_bringup turtlebot4_gz.launch.py world:=depot nav2:=false localization:=false slam:=false rviz:=true
   ```
   Wait for `[spawner_diffdrive_controller]: Configured and activated` (about 15 s here).
   If it does not appear within 3 min, stop everything, clean up (below), start again.
2. **Localization** (map_server + AMCL):
   ```bash
   ros2 launch turtlebot4_navigation localization.launch.py map:=$(ros2 pkg prefix turtlebot4_navigation)/share/turtlebot4_navigation/maps/depot.yaml use_sim_time:=true
   ```
   Wait for `[lifecycle_manager_localization]: Managed nodes are active`.
   If it does not appear within 90 s, Ctrl-C only this terminal and run the command again.
3. **Initial pose:** "2D Pose Estimate" in RViz. Check that
   `ros2 run tf2_ros tf2_echo map odom` prints a `Translation`.
4. **Nav2:**
   ```bash
   ros2 launch turtlebot4_navigation nav2.launch.py use_sim_time:=true
   ```
   Wait for `[lifecycle_manager_navigation]: Managed nodes are active` (RViz: "Navigation: active").
   If it does not appear within 2 min, Ctrl-C only this terminal and run the command again.

**Initial pose time limit:** set the pose (step 3) *before* starting Nav2. If Nav2 is started
without a pose, its global costmap waits for `map -> base_link` and the planner activation fails
after about 150 s (observed: 148 s between "Activating planner_server" and "Failed to change state
for node: planner_server" in the lifecycle_manager log, 2026-12-07). Nav2 then aborts and must be restarted.

**Stop by hand:** Ctrl-C terminal 4, then 3/2, then 1. Then clean up as below.

### Clean-up (by hand, only when stopping without the script)
Gazebo and the ros2 daemon often survive Ctrl-C. The `[g]` / `[r]` brackets keep each pattern
from matching the shell that runs the command.
```bash
pkill -f '[g]z sim'                                   # leftover Gazebo server/gui
pkill -f '[r]os2cli.daemon.daemonize'                 # ros2 daemon (restarts on demand)
ps -eo args | grep -E '^((/usr/bin/)?python3 )?/opt/ros/jazzy/|^gz sim|^(/bin/sh -c )?ruby /opt/ros/|ros2cli\.daemon\.daemonize'   # must print nothing
find /dev/shm -maxdepth 1 -user "$(id -u)" \( -name 'fastrtps_*' -o -name 'sem.fastrtps_*' \) -delete
```
Do the SHM step only when the `ps` line prints nothing; running nodes still use those files.

Not applied or tested: disabling SHM for the sim (`export FASTDDS_BUILTIN_TRANSPORTS=UDPv4`).

## Verification (repo script, 2026-12-07 01:48, one end-to-end run)
Started from an unrelated folder. Every stage was active on the first try:
sim 14 s, localization 4 s, Nav2 12 s after the pose.

| Check | Command | Result |
|---|---|---|
| odom -> base_link | `ros2 run tf2_ros tf2_echo odom base_link` | prints a Translation |
| map -> odom | `ros2 run tf2_ros tf2_echo map odom` | prints a Translation |
| Map published | `ros2 topic echo --once --qos-durability transient_local --qos-reliability reliable /map --field info` | 755 x 380 cells, 0.04 m |
| Localization / Nav2 active | `ros2 service call /lifecycle_manager_{localization,navigation}/is_active std_srvs/srv/Trigger` | `success=True` (both) |
| AMCL drops stopped | `grep -c 'Message Filter dropping'` on the run's logs, 30 s apart | 0 new lines |
| No dropped replies | `grep -c 'client will not receive response'` on the run's logs | 0 |
| CLI works | `ros2 node list \| wc -l` | 71 nodes, no hang |
| Clean stop | `kill -TERM <script pid>` (same handler as Ctrl-C), then `ps` and `ls /dev/shm` | no ROS/Gazebo process left, 0 SHM files |

`is_active` is what the RViz Nav2 panel shows: `libnav2_rviz_plugins.so` calls
`LifecycleManagerClient::is_active` for `lifecycle_manager_navigation` / `lifecycle_manager_localization`
and contains the "Navigation: active" text (`strings /opt/ros/jazzy/lib/libnav2_rviz_plugins.so`).

Earlier runs of the same staggered start (before the script moved into the repo): 2026-12-07
00:55 (all first try), 01:34 (localization needed a second try, see the table above), 01:38 (all first try).
