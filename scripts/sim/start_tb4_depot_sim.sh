#!/usr/bin/env bash
# Staggered start of the TurtleBot 4 depot simulation: sim + RViz -> localization ->
# (initial pose) -> Nav2. Ctrl-C stops everything this script started.
#
# Why: starting all ~70 ROS processes at once (turtlebot4_gz.launch.py nav2:=true
# localization:=true) overloads Fast DDS discovery on WSL. A lifecycle service reply
# can be dropped ("failed to send response ... client will not receive response"),
# and the lifecycle manager / controller spawner then waits forever (no map in RViz,
# no odom -> base_link). Starting the stages one after another avoids the burst, and
# the localization and Nav2 stages are restarted if they do not come up in time.
# Details: docs/tasks/M2_tb4_sim_fix_notes.md
#
# Usage:   scripts/sim/start_tb4_depot_sim.sh      (from any folder, any clone)
# Options (environment variables):
#   ROS_SETUP         ROS setup file      (default /opt/ros/jazzy/setup.bash)
#   TB4_SIM_LOG_DIR   parent log folder   (default $ROS_LOG_DIR or ~/.ros/log, + /tb4_sim)
# Uses only the installed TurtleBot 4 launch files; nothing is installed or changed.

ROS_SETUP="${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
if [ ! -f "$ROS_SETUP" ]; then
  echo "ERROR: ROS setup file not found: $ROS_SETUP (set ROS_SETUP)"; exit 1
fi
# shellcheck disable=SC1090
source "$ROS_SETUP"
ROS_PREFIX="$(dirname "$ROS_SETUP")"            # e.g. /opt/ros/jazzy

MAP="$(ros2 pkg prefix turtlebot4_navigation)/share/turtlebot4_navigation/maps/depot.yaml"
LOG_PARENT="${TB4_SIM_LOG_DIR:-${ROS_LOG_DIR:-$HOME/.ros/log}/tb4_sim}"
LOGDIR="$LOG_PARENT/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOGDIR" || { echo "ERROR: cannot create log folder $LOGDIR"; exit 1; }
PIDS=()   # launch PIDs (= session ids) in start order

say() { echo "[tb4_sim $(date +%H:%M:%S)] $*"; }

ros_procs() {
  # Running ROS / Gazebo programs. Matches how they start (command line begins with the
  # ROS prefix, gz sim, or the ros2 daemon), so editors, grep, or shells that merely
  # mention a ROS path in their arguments are not counted.
  ps -eo pid=,args= | grep -E "^ *[0-9]+ ((/usr/bin/)?python3 )?${ROS_PREFIX}/|^ *[0-9]+ gz sim|^ *[0-9]+ (/bin/sh -c )?ruby ${ROS_PREFIX}/.*gz sim|^ *[0-9]+ /usr/bin/python3 -c from ros2cli\.daemon"
}

clean_shm() {
  # Remove Fast DDS shared-memory files left by killed processes.
  # Only when no ROS process runs; otherwise the files may still be in use.
  if [ -n "$(ros_procs)" ]; then return 1; fi
  find /dev/shm -maxdepth 1 -user "$(id -u)" \
    \( -name 'fastrtps_*' -o -name 'sem.fastrtps_*' \) -delete 2>/dev/null
  return 0
}

start_launch() {  # $1 = log file, rest = "ros2 launch" arguments
  # setsid: the launch, its nodes and Gazebo share one new session whose id is the
  # launch pid. (Gazebo moves its server/gui to new process groups, but they stay in
  # this session.) Shutdown signals only that session, never other programs.
  local log=$1; shift
  setsid ros2 launch "$@" > "$log" 2>&1 &
  LAST_PID=$!
}

session_alive() { pgrep -s "$1" >/dev/null 2>&1; }

stop_launch() {  # $1 = pid (= session id) of a launch started by start_launch
  local p=$1
  session_alive "$p" || return
  kill -INT "$p" 2>/dev/null                 # like Ctrl-C on the launch itself
  for _ in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
  pkill -TERM -s "$p" 2>/dev/null            # leftovers of this launch only (e.g. gz sim server)
  for _ in $(seq 1 10); do session_alive "$p" || return; sleep 1; done
  pkill -KILL -s "$p" 2>/dev/null
}

shutdown_all() {
  trap - INT TERM
  say "stopping..."
  for (( i=${#PIDS[@]}-1; i>=0; i-- )); do stop_launch "${PIDS[$i]}"; done
  # The ros2 daemon is started by the CLI outside our sessions; stop exactly it.
  pkill -TERM -u "$(id -u)" -f '^/usr/bin/python3 -c from ros2cli\.daemon\.daemonize' 2>/dev/null
  sleep 2
  if ! clean_shm; then
    say "WARNING: shared memory not cleaned; these ROS/Gazebo processes are still running:"
    ros_procs | cut -c1-120
  fi
  say "stopped. Logs: $LOGDIR"
  exit 0
}
trap shutdown_all INT TERM

wait_for() {  # $1 = log file, $2 = regex, $3 = timeout seconds, $4 = launch pid
  local t=0
  while [ "$t" -lt "$3" ]; do
    grep -qE "$2" "$1" && return 0
    kill -0 "$4" 2>/dev/null || return 1
    sleep 2; t=$((t+2))
  done
  return 1
}

# Start a stage, restarting it (up to 3 tries) if its ready line does not appear.
# $1 = name, $2 = ready regex, $3 = timeout seconds, rest = "ros2 launch" arguments
run_stage() {
  local name=$1 ready=$2 timeout=$3; shift 3
  for attempt in 1 2 3; do
    local log="$LOGDIR/${name}_try${attempt}.log"
    say "starting $name (try $attempt) -> $log"
    start_launch "$log" "$@"
    local pid=$LAST_PID
    if wait_for "$log" "$ready" "$timeout" "$pid"; then
      PIDS+=("$pid"); say "$name is up"; return 0
    fi
    say "$name did not come up in ${timeout}s; restarting this stage"
    stop_launch "$pid"
    sleep 3
  done
  say "ERROR: $name failed 3 times, see $LOGDIR"; shutdown_all
}

# 0. Preflight: nothing old may be running, and no stale shared memory.
if [ -n "$(ros_procs)" ]; then
  say "ERROR: ROS/Gazebo processes are still running. Stop them first:"
  ros_procs | cut -c1-120
  exit 1
fi
clean_shm

# 1. Simulation + RViz (no localization, no Nav2 yet). Ready when diffdrive_controller
#    (the publisher of odom -> base_link) is active. Not retried: on failure, stop and rerun.
log1="$LOGDIR/sim.log"
say "starting simulation + RViz -> $log1"
start_launch "$log1" turtlebot4_gz_bringup turtlebot4_gz.launch.py world:=depot \
  nav2:=false localization:=false slam:=false rviz:=true
PIDS+=("$LAST_PID")
if ! wait_for "$log1" 'spawner_diffdrive_controller\]: Configured and activated' 180 "${PIDS[0]}"; then
  say "ERROR: diffdrive_controller did not start (no odom -> base_link). See $log1"
  shutdown_all
fi
say "simulation is up (odom -> base_link published)"
sleep 5

# 2. Localization (map_server + AMCL). Ready when its lifecycle manager is active.
run_stage localization 'lifecycle_manager_localization\]: .*Managed nodes are active' 90 \
  turtlebot4_navigation localization.launch.py map:="$MAP" use_sim_time:=true

# 3. Initial pose. map -> odom exists only after AMCL got it. Nav2 is started after it,
#    so the global costmap never times out waiting for map -> base_link.
say ">>> Set the initial pose in RViz now (2D Pose Estimate). Waiting for map -> odom..."
until timeout 4 ros2 run tf2_ros tf2_echo map odom 2>/dev/null | grep -q Translation; do
  sleep 1
done
say "map -> odom is available"

# 4. Nav2. Ready when its lifecycle manager is active (RViz Nav2 panel: "Navigation: active").
run_stage nav2 'lifecycle_manager_navigation\]: .*Managed nodes are active' 120 \
  turtlebot4_navigation nav2.launch.py use_sim_time:=true

say "ALL UP: Navigation is active. Press Ctrl-C here to stop everything cleanly."
wait
