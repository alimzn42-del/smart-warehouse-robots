#!/usr/bin/env python3
"""M11: CPU, RAM and simulation speed with N robots, then a TF check of every robot.

It starts warehouse_system.launch.py without the Gazebo window, measures while the robots
stand (idle) and while they drive between two shelves each (driving), checks TF and stops
everything. CPU and RAM are those of the whole WSL machine, this script included.

Usage, from the repo root, with ROS and ros2_ws/install sourced and no simulation running:
  python3 scripts/sim/measure_load.py 1        # number of robots: 1, 2 or 3

Output in docs/results/m11_load/:
  robots_N.csv   one line every 2 s, saved to disk at once (a crash keeps the data)
  summary.csv    one line per phase and robot count
  tf_check.csv   one line per robot
"""

import argparse
import csv
import math
import os
from functools import partial
from pathlib import Path
import signal
import subprocess
import sys
import time

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from tf2_msgs.msg import TFMessage
import yaml

REPO = Path(__file__).resolve().parents[2]
ROBOTS_FILE = REPO / 'ros2_ws/src/warehouse_bringup/config/robots.yaml'
COORDS_FILE = REPO / 'ros2_ws/src/warehouse_world/config/shelf_coords.yaml'
OUT_DIR = REPO / 'docs/results/m11_load'

# Each robot drives between two shelves in its own part of the map, so they never meet
ROUTES = [('shelf_1_1', 'shelf_2_8'), ('shelf_7_4', 'shelf_9_5'), ('shelf_13_1', 'shelf_14_8')]

SAMPLE_S = 2.0          # seconds between two samples (all times here are real time)
BEFORE_S = 10.0         # before the start: what the PC uses without our system
READY_TIMEOUT_S = 300.0
SETTLE_S = 30.0         # after everything is ready: let the start-up load go down
IDLE_S = 60.0
DRIVING_S = 180.0
STOP_S = 8.0            # after the goals are cancelled, before the TF check
TF_S = 5.0
RETRY_S = 3.0           # wait before the next goal after a refused or failed goal
MAX_POSE_ERROR_M = 0.3  # TF pose compared with the true pose in Gazebo

SAMPLE_FIELDS = ['phase', 'real_s', 'sim_s', 'cpu_percent', 'ram_gb']
SUMMARY_FIELDS = ['robots', 'phase', 'cpu_mean_percent', 'cpu_max_percent', 'ram_mean_gb',
                  'ram_max_gb', 'real_time_factor', 'goals_reached', 'goals_failed']
TF_FIELDS = ['robots', 'robot', 'chain_ok', 'map_x', 'map_y', 'true_x', 'true_y', 'error_m', 'ok']


def cpu_times():
    """Return (busy, total) CPU time since boot, all cores together."""
    with open('/proc/stat', encoding='utf-8') as f:
        values = [int(v) for v in f.readline().split()[1:9]]
    idle = values[3] + values[4]
    return sum(values) - idle, sum(values)


def ram_used_gb():
    """Return the used memory in GB."""
    with open('/proc/meminfo', encoding='utf-8') as f:
        info = {line.split(':')[0]: int(line.split()[1]) for line in f}
    return (info['MemTotal'] - info['MemAvailable']) / 1024 ** 2


def pose_2d(position, q):
    """Return (x, y, yaw) of a position and a quaternion."""
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
    return position.x, position.y, yaw


def chain(a, b):
    """Return transform a followed by transform b."""
    return (a[0] + math.cos(a[2]) * b[0] - math.sin(a[2]) * b[1],
            a[1] + math.sin(a[2]) * b[0] + math.cos(a[2]) * b[1],
            a[2] + b[2])


def merge_rows(path, fields, robots, rows):
    """Write rows into a CSV file; older rows of the same robot count are replaced."""
    old = []
    if path.exists():
        with open(path, newline='', encoding='utf-8') as f:
            old = [row for row in csv.DictReader(f) if int(row['robots']) != robots]
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(sorted(old + rows, key=lambda row: int(row['robots'])))


class Robot:
    """What the script knows about one robot."""

    def __init__(self, name, goals, nav):
        self.name = name
        self.goals = goals
        self.nav = nav
        self.true = None        # (x, y, yaw) in Gazebo
        self.tf = {}            # (parent, child) -> (x, y, yaw)
        self.next_goal = 0
        self.busy = False       # a goal is on the way
        self.handle = None
        self.retry_at = 0.0
        self.reached = 0
        self.failed = 0


class LoadMeter(Node):
    """Samples the load and drives the robots."""

    def __init__(self, count, sample_file):
        super().__init__('load_meter')
        with open(ROBOTS_FILE, encoding='utf-8') as f:
            names = [robot['name'] for robot in yaml.safe_load(f)['robots']][:count]
        with open(COORDS_FILE, encoding='utf-8') as f:
            shelves = yaml.safe_load(f)['shelves']
        self.robots = []
        for name, route in zip(names, ROUTES):
            goals = [shelves[shelf]['access'][0] for shelf in route]
            nav = ActionClient(self, NavigateToPose, f'/{name}/navigate_to_pose')
            robot = Robot(name, goals, nav)
            self.robots.append(robot)
            self.create_subscription(
                PoseStamped, f'/{name}/true_pose', partial(self.on_pose, robot), 1)
        self.sim_s = None       # simulation time, from the pose messages of the first robot
        self.driving = False
        self.samples = []
        self.start = time.monotonic()
        self.sample_file = sample_file
        self.writer = csv.DictWriter(sample_file, SAMPLE_FIELDS)
        self.writer.writeheader()

    # ---- messages ----

    def on_pose(self, robot, msg):
        """Save the true pose, and the simulation time."""
        robot.true = pose_2d(msg.pose.position, msg.pose.orientation)
        if robot is self.robots[0]:
            self.sim_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def on_tf(self, robot, msg):
        """Save the last value of every transform on /robotN/tf."""
        for t in msg.transforms:
            self.save_tf(robot.tf, t)

    @staticmethod
    def save_tf(store, t):
        """Save one transform under (parent, child)."""
        store[(t.header.frame_id, t.child_frame_id)] = pose_2d(
            t.transform.translation, t.transform.rotation)

    # ---- waiting and sampling ----

    def spin_for(self, seconds):
        """Handle messages for some seconds."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)

    def wait_ready(self, launch):
        """Wait until every robot has a pose and a Nav2 action server."""
        end = time.monotonic() + READY_TIMEOUT_S
        while True:
            missing = [r.name for r in self.robots
                       if r.true is None or not r.nav.server_is_ready()]
            if not missing:
                return
            if launch.poll() is not None:
                raise RuntimeError('the launch stopped, see its log file')
            if time.monotonic() > end:
                raise RuntimeError(f'not ready after {READY_TIMEOUT_S:.0f} s: {missing}')
            self.spin_for(1.0)

    def measure(self, phase, seconds):
        """Take a sample every SAMPLE_S seconds."""
        print(f'{phase}: {seconds:.0f} s ...', flush=True)
        end = time.monotonic() + seconds
        busy, total = cpu_times()
        while time.monotonic() < end:
            next_sample = time.monotonic() + SAMPLE_S
            while time.monotonic() < next_sample:
                rclpy.spin_once(self, timeout_sec=0.1)
                self.send_goals()
            new_busy, new_total = cpu_times()
            row = {
                'phase': phase,
                'real_s': round(time.monotonic() - self.start, 2),
                'sim_s': '' if self.sim_s is None else round(self.sim_s, 2),
                'cpu_percent': round(100 * (new_busy - busy) / (new_total - total), 1),
                'ram_gb': round(ram_used_gb(), 2),
            }
            busy, total = new_busy, new_total
            self.samples.append(row)
            self.writer.writerow(row)
            self.sample_file.flush()
            os.fsync(self.sample_file.fileno())

    def summary(self, phase):
        """Return the summary line of one phase."""
        rows = [row for row in self.samples if row['phase'] == phase]
        cpu = [row['cpu_percent'] for row in rows]
        ram = [row['ram_gb'] for row in rows]
        speed = ''
        if rows[0]['sim_s'] != '':
            speed = round((rows[-1]['sim_s'] - rows[0]['sim_s'])
                          / (rows[-1]['real_s'] - rows[0]['real_s']), 2)
        drives = phase == 'driving'
        return {
            'robots': len(self.robots), 'phase': phase,
            'cpu_mean_percent': round(sum(cpu) / len(cpu), 1), 'cpu_max_percent': max(cpu),
            'ram_mean_gb': round(sum(ram) / len(ram), 2), 'ram_max_gb': max(ram),
            'real_time_factor': speed,
            'goals_reached': sum(r.reached for r in self.robots) if drives else '',
            'goals_failed': sum(r.failed for r in self.robots) if drives else '',
        }

    # ---- driving ----

    def send_goals(self):
        """Give a new goal to every robot that has none."""
        if not self.driving:
            return
        for robot in self.robots:
            if robot.busy or time.monotonic() < robot.retry_at:
                continue
            pose = robot.goals[robot.next_goal]
            goal = NavigateToPose.Goal()
            goal.pose.header.frame_id = 'map'
            goal.pose.pose.position.x = float(pose['x'])
            goal.pose.pose.position.y = float(pose['y'])
            goal.pose.pose.orientation.z = math.sin(pose['yaw'] / 2)
            goal.pose.pose.orientation.w = math.cos(pose['yaw'] / 2)
            robot.busy = True
            robot.nav.send_goal_async(goal).add_done_callback(partial(self.on_accepted, robot))

    def on_accepted(self, robot, future):
        """Nav2 accepted or refused the goal."""
        robot.handle = future.result()
        if not robot.handle.accepted:
            print(f'{robot.name}: goal refused', flush=True)
            self.goal_failed(robot)
            return
        if not self.driving:        # accepted after stop_driving
            robot.handle.cancel_goal_async()
        robot.handle.get_result_async().add_done_callback(partial(self.on_result, robot))

    def on_result(self, robot, future):
        """End of a goal: go to the other shelf."""
        robot.handle = None
        if not self.driving:
            robot.busy = False      # cancelled by stop_driving
        elif future.result().status == GoalStatus.STATUS_SUCCEEDED:
            robot.busy = False
            robot.reached += 1
            robot.next_goal = 1 - robot.next_goal
        else:
            print(f'{robot.name}: goal failed', flush=True)
            self.goal_failed(robot)

    @staticmethod
    def goal_failed(robot):
        """Count the failure and try the other shelf a little later."""
        robot.handle = None
        robot.busy = False
        robot.failed += 1
        robot.next_goal = 1 - robot.next_goal
        robot.retry_at = time.monotonic() + RETRY_S

    def stop_driving(self):
        """Cancel the goals and wait until the robots stand."""
        self.driving = False
        for robot in self.robots:
            if robot.handle is not None:
                robot.handle.cancel_goal_async()
        self.spin_for(STOP_S)

    # ---- TF ----

    def check_tf(self):
        """Compare map -> odom -> base_link of every robot with its true pose in Gazebo."""
        common = {}
        subscriptions = [self.create_subscription(
            TFMessage, '/tf', lambda msg: [self.save_tf(common, t) for t in msg.transforms], 100)]
        for robot in self.robots:
            subscriptions.append(self.create_subscription(
                TFMessage, f'/{robot.name}/tf', partial(self.on_tf, robot), 100))
        self.spin_for(TF_S)
        for subscription in subscriptions:
            self.destroy_subscription(subscription)

        rows = []
        for robot in self.robots:
            row = {'robots': len(self.robots), 'robot': robot.name, 'chain_ok': False, 'ok': False}
            links = [('map', 'odom'), ('odom', 'base_link')]
            missing = [f'{parent} -> {child}' for parent, child in links
                       if (parent, child) not in robot.tf]
            if missing:
                print(f'{robot.name}: missing on /{robot.name}/tf: {missing}')
            else:
                x, y, _ = chain(robot.tf[links[0]], robot.tf[links[1]])
                error = math.hypot(x - robot.true[0], y - robot.true[1])
                row.update(chain_ok=True, map_x=round(x, 2), map_y=round(y, 2),
                           true_x=round(robot.true[0], 2), true_y=round(robot.true[1], 2),
                           error_m=round(error, 3), ok=error <= MAX_POSE_ERROR_M)
            rows.append(row)
        if common:
            print(f'WARNING: transforms on the common /tf topic: {sorted(common)}')
        else:
            print('common /tf topic: empty, as it should be')
        return rows


def running_simulation():
    """Return the processes of a simulation that is already running."""
    result = subprocess.run(['pgrep', '-af', 'gz sim|component_container|parameter_bridge'],
                            capture_output=True, text=True, check=False)
    return result.stdout.strip()


def stop_launch(launch):
    """Stop the launch and everything it started."""
    print('stopping the simulation ...', flush=True)
    for sig, wait_s in ((signal.SIGINT, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(launch.pid, sig)
        except ProcessLookupError:
            break
        try:
            launch.wait(wait_s)
        except subprocess.TimeoutExpired:
            pass
    left = running_simulation()
    if left:
        print(f'WARNING: still running, stop them before the next run:\n{left}')


def print_table(fields, rows):
    """Print rows as a table."""
    lines = [fields] + [[str(row.get(field, '')) for field in fields] for row in rows]
    widths = [max(len(line[i]) for line in lines) for i in range(len(fields))]
    for line in lines:
        print('  '.join(cell.ljust(width) for cell, width in zip(line, widths)))


def main():
    """One measurement run."""
    parser = argparse.ArgumentParser(description='Load of the simulation with N robots')
    parser.add_argument('robots', type=int, choices=range(1, len(ROUTES) + 1))
    count = parser.parse_args().robots

    left = running_simulation()
    if left:
        sys.exit(f'a simulation is still running, stop it first:\n{left}')

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = Path.home() / f'.ros/log/m11_load_{count}.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f'log of the launch: {log_path}')

    rclpy.init()
    launch = None
    with open(OUT_DIR / f'robots_{count}.csv', 'w', newline='', encoding='utf-8') as sample_file, \
            open(log_path, 'w', encoding='utf-8') as log_file:
        meter = LoadMeter(count, sample_file)
        try:
            meter.measure('before', BEFORE_S)
            launch = subprocess.Popen(
                ['ros2', 'launch', 'warehouse_bringup', 'warehouse_system.launch.py',
                 'gui:=false', f'robot_count:={count}'],
                stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
            print('waiting for Gazebo and Nav2 ...', flush=True)
            meter.wait_ready(launch)
            meter.spin_for(SETTLE_S)
            meter.measure('idle', IDLE_S)
            meter.driving = True
            meter.measure('driving', DRIVING_S)
            meter.stop_driving()
            tf_rows = meter.check_tf()
        finally:
            if launch is not None:
                stop_launch(launch)

    summary = [meter.summary(phase) for phase in ('before', 'idle', 'driving')]
    merge_rows(OUT_DIR / 'summary.csv', SUMMARY_FIELDS, count, summary)
    merge_rows(OUT_DIR / 'tf_check.csv', TF_FIELDS, count, tf_rows)
    print()
    print_table(SUMMARY_FIELDS, summary)
    print()
    print_table(TF_FIELDS, tf_rows)
    for robot in meter.robots:
        print(f'{robot.name}: {robot.reached} goals reached, {robot.failed} failed')


if __name__ == '__main__':
    main()
