#!/usr/bin/env bash
# Checked start of our warehouse: Gazebo + 3 robots -> grasp node -> keepout mask -> Nav2 per robot.
# Ctrl-C, or closing the terminal, stops everything this script started.
#
# Why: warehouse_system.launch.py starts the same things by time only. On WSL Fast DDS can lose
# a service reply while Nav2 starts ("client will not receive response"). The Nav2 of that robot
# then never becomes active, and the robot stands still for the whole run. This script waits
# until each Nav2 is active and starts it again if it is not.
# Details: docs/tasks/M2_tb4_sim_fix_notes.md
#
# Usage:   scripts/sim/start_warehouse.sh [gui:=false] [robot_count:=N]
# Then, in another terminal: ros2 run warehouse_brain brain_node
# Build ros2_ws first (colcon build).

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROS_SETUP="${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
WS_SETUP="$REPO/ros2_ws/install/setup.bash"
for file in "$ROS_SETUP" "$WS_SETUP"; do
  if [ ! -f "$file" ]; then echo "ERROR: file not found: $file"; exit 1; fi
  # shellcheck disable=SC1090
  source "$file"
done

TIMEOUT_S=60            # a part that is not active after this time is started again
LOGDIR="${ROS_LOG_DIR:-$HOME/.ros/log}/warehouse/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOGDIR" || { echo "ERROR: cannot create log folder $LOGDIR"; exit 1; }
LAST_PID=               # PID of the newest launch, ready or not
PIDS=()                 # PIDs (= session ids) of the launches that are ready

say() { echo "[warehouse $(date +%H:%M:%S)] $*"; }

old_programs() {
  # The start of the command line decides, so an editor with such a file open does not count
  ps -eo pid=,args= | grep -E "^ *[0-9]+ (/usr/bin/|/bin/)?((python3|ruby) )?($(dirname "$ROS_SETUP")/|$REPO/ros2_ws/install/|gz sim)"
}

start_launch() {        # $1 = log file, rest = "ros2 launch" arguments
  # setsid: the launch and all its programs share one session, whose id is the launch PID
  local log=$1; shift
  : > "$log"
  setsid ros2 launch "$@" > "$log" 2>&1 &
  LAST_PID=$!
}

stop_launches() {       # arguments = PIDs of start_launch; all are stopped at the same time
  local ids; ids=$(IFS=,; echo "$*")
  kill -INT "$@" 2>/dev/null                    # like Ctrl-C on every launch
  for _ in $(seq 1 10); do pgrep -s "$ids" >/dev/null || return; sleep 1; done
  pkill -TERM -s "$ids"                         # leftovers, for example the Gazebo server
  sleep 3
  pkill -KILL -s "$ids"
}

stop_all() {
  trap '' INT TERM HUP      # a second Ctrl-C must not leave half of it running
  say "stopping..."
  [ -n "$LAST_PID" ] && stop_launches "${PIDS[@]}" "$LAST_PID"
  say "stopped. Logs: $LOGDIR"
  exit "${1:-0}"
}
trap stop_all INT TERM HUP

wait_for() {            # $1 = log file, $2 = regex, $3 = number of lines, $4 = seconds, $5 = PID
  local t=0
  while [ "$t" -lt "$4" ]; do
    [ "$(grep -caE "$2" "$1")" -ge "$3" ] && return 0
    kill -0 "$5" 2>/dev/null || return 1
    sleep 1; t=$((t+1))
  done
  return 1
}

start_checked() {       # $1 = name, $2 = lifecycle managers in it, rest = "ros2 launch" arguments
  # Start a launch and wait until its managers are active; start it again if they are not
  local name=$1 count=$2 log; shift 2
  for try in 1 2 3; do
    say "$name (try $try)..."
    log="$LOGDIR/${name}_try$try.log"
    start_launch "$log" "$@"
    if wait_for "$log" 'lifecycle_manager_[a-z_]+\]: .*Managed nodes are active' \
        "$count" "$TIMEOUT_S" "$LAST_PID"; then
      PIDS+=("$LAST_PID"); return
    fi
    say "$name did not become active"
    stop_launches "$LAST_PID"
  done
  say "ERROR: $name failed 3 times, see $LOGDIR"; stop_all 1
}

# 0. Nothing old may run; then remove the shared memory files of killed programs
ros2 daemon stop >/dev/null 2>&1
if [ -n "$(old_programs)" ]; then
  say "ERROR: these ROS or Gazebo programs still run, stop them first:"
  old_programs | cut -c1-150
  exit 1
fi
find /dev/shm -maxdepth 1 -user "$(id -u)" \
  \( -name 'fastrtps_*' -o -name 'sem.fastrtps_*' \) -delete 2>/dev/null

# robots.yaml -> one line per robot: name x y yaw
mapfile -t ROBOTS < <(python3 - "$REPO/ros2_ws/src/warehouse_bringup/config/robots.yaml" <<'PY'
import sys
import yaml
for r in yaml.safe_load(open(sys.argv[1], encoding='utf-8'))['robots']:
    print(r['name'], r['x'], r['y'], r['yaw'])
PY
)
for arg in "$@"; do     # the simulation gets robot_count too; 0 = all, as in the launch files
  n=${arg#robot_count:=}
  if [ "$n" != "$arg" ] && [ "$n" -gt 0 ]; then ROBOTS=("${ROBOTS[@]:0:$n}"); fi
done

# 1. Gazebo and the robots. Ready when every spawn program has ended without an error.
say "Gazebo and ${#ROBOTS[@]} robots..."
start_launch "$LOGDIR/sim.log" warehouse_bringup warehouse_multi_sim.launch.py "$@"
PIDS+=("$LAST_PID")
if ! wait_for "$LOGDIR/sim.log" '\[create-[0-9]+\]: process has finished cleanly' \
    "${#ROBOTS[@]}" 120 "$LAST_PID"; then
  say "ERROR: not all robots appeared, see $LOGDIR/sim.log"; stop_all 1
fi
sleep 5

# 2. Grasp node
say "grasp node..."
start_launch "$LOGDIR/grasp.log" warehouse_bringup warehouse_grasp.launch.py
PIDS+=("$LAST_PID")
sleep 5

# 3. Keepout mask (A7), once for all robots. Skipped as long as its launch file does not exist.
if [ -f "$(ros2 pkg prefix --share warehouse_bringup)/launch/warehouse_keepout.launch.py" ]; then
  start_checked keepout 1 warehouse_bringup warehouse_keepout.launch.py
fi

# 4. Nav2, one robot after the other. Ready when its two lifecycle managers report active.
for robot in "${ROBOTS[@]}"; do
  read -r name x y yaw <<< "$robot"
  start_checked "nav_$name" 2 warehouse_bringup warehouse_nav.launch.py \
    namespace:="$name" x_pose:="$x" y_pose:="$y" yaw:="$yaw" rviz:=false
done

say "ALL READY: start the brain in another terminal. Ctrl-C here stops everything."
wait
