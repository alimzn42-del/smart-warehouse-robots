"""M17: central brain. Reveals the orders, gives the tasks and drives the robots."""

# Decisions: rule_policy.py (robot and slot). Orders and boxes: warehouse_state.py.
# This node: robots (Nav2 action), boxes in Gazebo (grasp services) and the locks.
# Lock rule: a robot goes to a stop point only after the point is locked in its name,
# and the lock opens only when the robot has left the point.
# The pickup and the door are locked only by a robot that is near them; before that,
# the robot goes to a waiting point.

from collections import deque
from functools import partial
import json
import math
import os

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import BatteryState
from warehouse_brain.rl_policy import RLPolicy
from warehouse_brain.rule_policy import RulePolicy
from warehouse_brain.status_publisher import StatusPublisher
from warehouse_brain.warehouse_grid import WarehouseGrid
from warehouse_brain.warehouse_state import CARRIED, QUEUE, WarehouseState
from warehouse_interfaces.srv import AttachBox, DetachBox, RemoveBox, SpawnBox
import yaml

TICK_S = 0.5
MAX_TRIES = 3               # failures on one shelf before another slot is chosen
RETRY_WAIT_S = 5.0          # wait after a failure
# Farther than this from a point, its lock opens. More than REACHED_M, and so small that a robot
# at a waiting point has left every shelf (checked in make_wait_poses). Otherwise: deadlock.
LEAVE_DISTANCE_M = 0.7
STATION_LEAVE_M = 1.5       # same, for the pickup and the door
STATION_LOCK_M = 4.0        # the pickup and the door are locked only from this distance
REACHED_M = 0.5             # farther than this from the goal, it was not really reached
# An answer of Nav2 or of the grasp node can get lost (WSL). Then the same request is sent again;
# this is safe: a robot that is already there answers at once, and the grasp services answer
# success when the work is already done and refuse late repeats. Times in simulation seconds.
ANSWER_S = 5.0              # a grasp service has not answered
STILL_NEAR_S = 20.0         # a robot with a goal stands still at its goal
STILL_S = 90.0              # ... or on the way. Longer: Nav2 first tries to free itself
STILL_M = 0.1               # a robot that moved less than this stands still
MAX_REPEATS = 1             # then the goal counts as failed
GOAL_TOLERANCE_M = 0.25     # Nav2 stops this far from a goal (xy_goal_tolerance)
HOME_TOLERANCE_M = 0.5      # closer than this to its parking place, the robot is parked
PICKUP_YAW = math.pi        # facing the line
DOOR_YAW = 0.0              # facing the customer
CHARGER_YAW = -math.pi / 2  # facing the bottom wall charger
# Cells where robots wait for a station; both are in the inner lanes of the corridors
WAIT_CELLS = {'pickup': [(2, 6), (2, 3)], 'door': [(12, 6), (12, 3)]}

# Robot status
IDLE = 'idle'
PARKING = 'parking'         # on the way to its parking place, can be interrupted
WAITING = 'waiting'         # on the way to a waiting point or standing there
GOING = 'going'             # on the way to a locked point
WORKING = 'working'         # the grasp service is moving a box
CHARGING = 'charging'       # sitting on a charger until charge_until


def read_yaml(package, name):
    """Read config/<name> of a package."""
    path = os.path.join(get_package_share_directory(package), 'config', name)
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def read_scenario(path):
    """Read a scenario file and check it against the data contract."""
    from shared.order_generator import validate     # found through warehouse_grid.REPO_ROOT
    with open(path, encoding='utf-8') as f:
        scenario = json.load(f)
    problems = validate(scenario)
    if problems:
        raise ValueError(f'invalid scenario {path}:\n - ' + '\n - '.join(problems[:10]))
    return scenario


def point_of(pose):
    """Return the key of a stop point."""
    return pose['x'], pose['y']


class Robot:
    """What the brain knows about one robot."""

    def __init__(self, name, home, nav):
        """Start idle, position unknown."""
        self.name = name
        self.home = home            # parking pose
        self.nav = nav              # Nav2 action client
        self.x = None
        self.y = None
        self.tasks = deque()        # boxes, the current one first
        self.status = IDLE
        self.goal_id = 0            # number of the last goal; answers of older goals are ignored
        self.goal = None            # pose of the goal that has no result yet
        self.handle = None          # Nav2 handle of this goal, to cancel it
        self.repeats = 0            # how often this goal was sent again
        self.still_at = None        # where and since when the robot stands still
        self.still_s = 0.0
        self.work_started = 0.0     # when the last attach or detach was first sent; its number
        self.work_s = 0.0           # when it was last sent
        self.target = None          # locked point it goes to or works at
        self.tries = 0
        self.retry_at = 0.0
        self.banned = set()         # slots that could not be reached with the current box
        self.battery = 1.0          # fraction 0..1 from /<name>/battery (A6)

    def distance(self, point):
        """Return the distance to a point in metres."""
        return math.hypot(self.x - point[0], self.y - point[1])


class BrainNode(Node):
    """Central brain of the warehouse."""

    def __init__(self):
        """Read the files, connect to the robots and to the grasp node."""
        super().__init__('brain_node', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        default = os.path.join(get_package_share_directory('warehouse_brain'),
                               'config', 'scenario_small.json')
        scenario = read_scenario(self.declare_parameter('scenario', default).value)
        coords = read_yaml('warehouse_world', 'shelf_coords.yaml')

        self.grid = WarehouseGrid()
        self.state = WarehouseState(scenario, coords['shelves'], coords['shelf_levels'],
                                    self.grid.layout.delivery_door_capacity)
        self.policy = self.make_policy(self.declare_parameter('policy', 'rule').value,
                                       scenario['generator']['settings'])

        # place name -> stop poses
        self.places = {name: shelf['access'] for name, shelf in coords['shelves'].items()}
        stations = coords['stations']
        self.places['pickup'] = [{**stations['pickup'][0], 'yaw': PICKUP_YAW}]
        self.places['door'] = [{**stations['delivery_door'][0], 'yaw': DOOR_YAW}]
        self.places['charger'] = [{**p, 'yaw': CHARGER_YAW} for p in stations['charger']]
        self.charger_points = {point_of(p) for p in self.places['charger']}
        bat_cfg = read_yaml('warehouse_battery', 'battery.yaml')
        self.low_battery = float(bat_cfg['low_threshold'])
        self.charge_until = float(bat_cfg['charge_until'])
        self.charge_per_second = float(bat_cfg['charge_per_second'])
        self.wait_poses = {place: self.make_wait_poses(place) for place in WAIT_CELLS}
        self.station_points = {point_of(self.places[place][0]) for place in WAIT_CELLS}
        self.locks = {}             # point -> robot name
        self.box_requests = {}      # spawn or remove, not done yet -> (client, request, time)

        self.robots = {}
        for entry in read_yaml('warehouse_bringup', 'robots.yaml')['robots']:
            name = entry['name']
            home = {key: entry[key] for key in ('x', 'y', 'yaw')}
            nav = ActionClient(self, NavigateToPose, f'/{name}/navigate_to_pose')
            self.robots[name] = Robot(name, home, nav)
            self.create_subscription(
                PoseStamped, f'/{name}/true_pose', partial(self.on_pose, self.robots[name]), 1)
            self.create_subscription(
                BatteryState, f'/{name}/battery',
                partial(self.on_battery, self.robots[name]), 10)

        self.spawn_client = self.create_client(SpawnBox, 'spawn_box')
        self.attach_client = self.create_client(AttachBox, 'attach_box')
        self.detach_client = self.create_client(DetachBox, 'detach_box')
        self.remove_client = self.create_client(RemoveBox, 'remove_box')

        self.start_s = None         # simulation time when the scenario starts
        self.done = False
        self.create_timer(TICK_S, self.tick)
        self.status_publisher = StatusPublisher(self)   # /warehouse/robots, /warehouse/boxes

    def make_policy(self, name, settings):
        """Return the fixed rules (rule) or the trained model (rl)."""
        if name not in ('rule', 'rl'):
            raise ValueError(f'unknown policy: {name!r}, use rule or rl')
        self.get_logger().info(f'policy: {name}')
        if name == 'rule':
            return RulePolicy(self.grid, self.state.slots)
        default = os.path.join(get_package_share_directory('warehouse_brain'),
                               'config', 'rl_policy.npz')
        model = self.declare_parameter('model', default).value
        n_robots = len(read_yaml('warehouse_bringup', 'robots.yaml')['robots'])
        try:
            policy = RLPolicy(self.grid, self.state.slots, n_robots, model)
            difference = policy.outside_training(settings)      # reads the file too
        except Exception as error:      # no file, damaged file, other robots or map
            return self.rules_instead(error)
        if difference:
            self.get_logger().warning(f'outside the training of the model: {difference}')
        return policy

    def rules_instead(self, error):
        """Report why the model cannot be used; return the fixed rules (M20)."""
        self.get_logger().error('the model failed, the rules decide from now on: '
                                f'{type(error).__name__}: {error}')
        return RulePolicy(self.grid, self.state.slots)

    def make_wait_poses(self, place):
        """Return the waiting poses of a station, facing it."""
        station = self.places[place][0]
        shelf_poses = [(name, pose) for name, poses in self.places.items()
                       if name not in WAIT_CELLS for pose in poses]
        poses = []
        for cell in WAIT_CELLS[place]:
            if cell not in self.grid.walkable:
                raise ValueError(f'waiting cell {cell} of {place} is not walkable')
            x, y = self.grid.layout.cell_center_m(*cell)
            if math.hypot(x - station['x'], y - station['y']) > STATION_LOCK_M:
                raise ValueError(f'waiting cell {cell} is too far from {place}')
            for name, pose in shelf_poses:
                distance = math.hypot(x - pose['x'], y - pose['y'])
                if distance - GOAL_TOLERANCE_M <= LEAVE_DISTANCE_M:
                    raise ValueError(f'waiting cell {cell} is too close to {name}')
            poses.append({'x': x, 'y': y, 'yaw': station['yaw']})
        return poses

    # ---- time and start ----

    def clock_s(self):
        """Return the simulation time in seconds."""
        return self.get_clock().now().nanoseconds * 1e-9

    def now_s(self):
        """Return the seconds since the scenario started."""
        return self.clock_s() - self.start_s

    def log(self, text):
        """Log with the scenario time."""
        self.get_logger().info(f'[{self.now_s():6.1f} s] {text}')

    def warn(self, text):
        """Log a warning with the scenario time."""
        self.get_logger().warning(f'[{self.now_s():6.1f} s] {text}')

    def missing(self):
        """Return what the brain still waits for."""
        names = []
        for robot in self.robots.values():
            if robot.x is None:
                names.append(f'pose of {robot.name}')
            if not robot.nav.server_is_ready():
                names.append(f'Nav2 of {robot.name}')
        for client in (self.spawn_client, self.attach_client,
                       self.detach_client, self.remove_client):
            if not client.service_is_ready():
                names.append(client.srv_name)
        return names

    def on_pose(self, robot, msg):
        """Save the position of a robot."""
        robot.x, robot.y = msg.pose.position.x, msg.pose.position.y

    def on_battery(self, robot, msg):
        """Save the battery fraction (0..1) of a robot."""
        robot.battery = float(msg.percentage)

    # ---- main loop ----

    def tick(self):
        """Run one step: events, decisions, locks, robots."""
        if self.start_s is None:
            missing = self.missing()
            if missing:
                self.get_logger().info('waiting for: ' + ', '.join(missing),
                                       throttle_duration_sec=5.0)
                return
            self.start_s = self.clock_s()
            self.log('everything is ready, the scenario starts')
        now = self.now_s()
        self.process_events(now)
        self.process_handovers(now)
        self.give_tasks()
        self.open_locks()
        self.repeat_box_requests(now)
        for robot in self.robots.values():
            self.check_answer(robot, now)
            self.drive(robot, now)

    def process_events(self, now):
        """Reveal the events; show every new box in Gazebo."""
        for event in self.state.reveal_events(now):
            data = event['data']
            if event['type'] == 'box_arrived':
                self.log(f"box {data['order_id']}/{data['box_index']} arrived")
                self.call_box_service(self.spawn_client,
                                      SpawnBox.Request(started_s=self.clock_s()),
                                      data['order_id'], data['box_index'])
            else:
                self.log(f"{event['type']}: order {data['order_id']}")

    def process_handovers(self, now):
        """Give the finished orders to their customers."""
        for order in self.state.hand_over(now):
            preparation = now - max(order.customer_s, order.completed_s)
            self.log(f'order {order.order_id} delivered, preparation {preparation:.0f} s')
            for box in self.state.boxes_of(order.order_id):
                self.call_box_service(self.remove_client, RemoveBox.Request(),
                                      box.order_id, box.box_index)
        # Wait for the removes too: a box left at the door would block a second run
        if self.state.finished() and not self.box_requests and not self.done:
            self.done = True
            used = 'the model' if isinstance(self.policy, RLPolicy) else 'the rules'
            self.log(f'ALL ORDERS DELIVERED (at the end {used} decided)')

    def call_box_service(self, client, request, order_id, box_index):
        """Call spawn_box or remove_box; repeat_box_requests repeats it until it succeeds."""
        request.order_id, request.box_index = order_id, box_index
        key = (client.srv_name, order_id, box_index)
        self.box_requests[key] = (client, request, self.now_s())
        client.call_async(request).add_done_callback(partial(self.on_box_answer, key))

    def on_box_answer(self, key, future):
        """Forget a spawn or remove request that succeeded."""
        answer = future.result()
        if answer.success:
            self.box_requests.pop(key, None)
        elif key in self.box_requests:
            self.warn(f'{key[0]} refused: {answer.message}')

    def repeat_box_requests(self, now):
        """Send every spawn or remove request again that did not succeed in time."""
        for key, (client, request, sent_s) in list(self.box_requests.items()):
            if now - sent_s > ANSWER_S:
                name, order_id, box_index = key
                self.warn(f'{name} for box {order_id}/{box_index}: sending it again')
                self.call_box_service(client, request, order_id, box_index)

    def must_charge(self, robot):
        """Return True when the battery is low and the robot carries no box."""
        carrying = bool(robot.tasks) and robot.tasks[0].state == CARRIED
        return not carrying and robot.battery * 100.0 < self.low_battery

    def charging_info(self):
        """Return {robot name: (seconds until charged, start cell or None)}."""
        # Robots that charge, drive to a charger, or wait for one (or for a retry), as in the env
        info = {}
        for robot in self.robots.values():
            charge_s = max(0.0, self.charge_until - robot.battery * 100.0) / self.charge_per_second
            if robot.status == CHARGING:
                info[robot.name] = (charge_s, None)
                continue
            if robot.status == GOING and robot.target in self.charger_points:
                chargers = [robot.target]
            elif robot.status in (IDLE, PARKING) and self.must_charge(robot):
                chargers = self.charger_points
            else:
                continue
            cell = self.grid.cell_at(robot.x, robot.y)
            path = self.grid.path(cell, [self.grid.cell_at(*point) for point in chargers])
            info[robot.name] = (len(path) * self.grid.time['move_cell_s'] + charge_s,
                                path[-1] if path else cell)
        return info

    def give_tasks(self):
        """Ask the policy until no decision is left."""
        decision = self.state.next_decision()
        while decision is not None:
            kind, box = decision
            view = {robot.name: (self.grid.cell_at(robot.x, robot.y), list(robot.tasks))
                    for robot in self.robots.values()}
            name, slot = self.choose(kind, box, view)
            if kind == 'store':
                self.state.assign_store(box, slot, name)
                shelf, level = self.state.slots[slot]
                goal = f'{shelf} floor {level}'
            else:
                self.state.assign_door(box, name)
                goal = 'door'
            self.robots[name].tasks.append(box)
            self.log(f'decision: box {box.order_id}/{box.box_index} -> {name}, {goal}')
            decision = self.state.next_decision()

    def choose(self, kind, box, view):
        """Return (robot name, slot) from the model or the rules."""
        charging_info = self.charging_info()
        if isinstance(self.policy, RLPolicy):
            batteries = {r.name: r.battery for r in self.robots.values()}
            try:
                return self.policy.choose(self.state, kind, box, view, batteries, charging_info)
            except Exception as error:
                self.policy = self.rules_instead(error)     # for the rest of the run
        return self.policy.choose(self.state, kind, box, view, charging_info)

    # ---- locks ----

    def open_locks(self):
        """Open the lock of every point that its robot has left."""
        for point, name in list(self.locks.items()):
            robot = self.robots[name]
            leave_m = STATION_LEAVE_M if point in self.station_points else LEAVE_DISTANCE_M
            if point != robot.target and robot.distance(point) > leave_m:
                del self.locks[point]

    def may_lock(self, robot, place):
        """Return True for a shelf, or when the robot is near the station."""
        if place not in self.wait_poses:
            return True
        return robot.distance(point_of(self.places[place][0])) <= STATION_LOCK_M

    def free_pose(self, robot, poses):
        """Return a pose of the list that is free for this robot, or None."""
        free = [pose for pose in poses
                if self.locks.get(point_of(pose), robot.name) == robot.name]
        if not free:
            return None
        cell = self.grid.cell_at(robot.x, robot.y)
        free.sort(key=lambda pose: len(
            self.grid.path(cell, [self.grid.cell_at(pose['x'], pose['y'])])))
        return free[robot.tries % len(free)]        # after a failure, try the other side

    # ---- robots ----

    def next_place(self, box):
        """Return the name of the next place of a task."""
        if box.state == QUEUE:
            return 'pickup'
        if box.slot is None:
            return 'door'
        return self.state.slots[box.slot][0]

    def drive(self, robot, now):
        """Send the robot to its next place, a waiting point or its parking place."""
        if robot.status in (GOING, WORKING) or now < robot.retry_at:
            return
        if robot.status == CHARGING:
            if robot.battery * 100.0 >= self.charge_until:
                self.log(f'{robot.name} finished charging ({robot.battery * 100.0:.0f}%)')
                robot.status = IDLE
                robot.target = None
            else:
                return
        if robot.status in (IDLE, PARKING) and self.must_charge(robot):
            pose = self.free_pose(robot, self.places['charger'])
            if pose is not None:
                self.go_locked(robot, pose, GOING, 'charger')
            return
        if robot.tasks:
            place = self.next_place(robot.tasks[0])
            pose = self.free_pose(robot, self.places[place])
            if pose is not None and self.may_lock(robot, place):
                self.go_locked(robot, pose, GOING, place)
                return
            if robot.status == WAITING:
                return
            if place in self.wait_poses:
                pose = self.free_pose(robot, self.wait_poses[place])
                if pose is not None:
                    self.go_locked(robot, pose, WAITING, f'waiting point of {place}')
                    return
            if robot.tasks[0].state == CARRIED:
                return                              # it waits where it is, with its box
        if robot.status == IDLE and robot.distance(point_of(robot.home)) > HOME_TOLERANCE_M:
            self.log(f'{robot.name} -> parking')
            self.send_goal(robot, robot.home, PARKING)

    def check_answer(self, robot, now):
        """Send the request of a robot again when its answer seems to be lost."""
        if robot.goal is not None:
            self.check_goal(robot, now)
        elif robot.status == WORKING and now - robot.work_s > ANSWER_S:
            self.warn(f'{robot.name}: no answer of the grasp node, asking again')
            self.send_work(robot)

    def check_goal(self, robot, now):
        """Send the goal again when the robot stands still for too long."""
        if robot.distance(robot.still_at) > STILL_M:
            robot.still_at, robot.still_s = (robot.x, robot.y), now
            return
        near = robot.distance(point_of(robot.goal)) <= REACHED_M
        if now - robot.still_s < (STILL_NEAR_S if near else STILL_S):
            return
        if robot.repeats >= MAX_REPEATS:
            self.warn(f'{robot.name}: still no answer of Nav2')
            if robot.handle is not None:
                robot.handle.cancel_goal_async()
            self.on_goal_end(robot, robot.goal_id, False)
            return
        self.warn(f'{robot.name}: stands still without an answer of Nav2, sending the goal again')
        repeats = robot.repeats + 1
        self.send_goal(robot, robot.goal, robot.status)
        robot.repeats = repeats

    def go_locked(self, robot, pose, status, text):
        """Lock a point in the name of the robot and send the robot there."""
        robot.target = point_of(pose)
        self.locks[robot.target] = robot.name
        self.log(f'{robot.name} -> {text}')
        self.send_goal(robot, pose, status)

    def send_goal(self, robot, pose, status):
        """Send a Nav2 goal; a new goal replaces the one that is running."""
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        goal.pose.pose.position.x = float(pose['x'])
        goal.pose.pose.position.y = float(pose['y'])
        goal.pose.pose.orientation.z = math.sin(pose['yaw'] / 2)
        goal.pose.pose.orientation.w = math.cos(pose['yaw'] / 2)
        robot.status = status
        robot.goal = pose
        robot.handle = None
        robot.repeats = 0
        robot.still_at, robot.still_s = (robot.x, robot.y), self.now_s()
        robot.goal_id += 1
        robot.nav.send_goal_async(goal).add_done_callback(
            partial(self.on_goal_answer, robot, robot.goal_id))

    def on_goal_answer(self, robot, goal_id, future):
        """Nav2 accepted or refused the goal."""
        handle = future.result()
        if not handle.accepted:
            self.on_goal_end(robot, goal_id, False)
            return
        if goal_id == robot.goal_id:
            robot.handle = handle
        handle.get_result_async().add_done_callback(
            lambda result: self.on_goal_end(
                robot, goal_id, result.result().status == GoalStatus.STATUS_SUCCEEDED))

    def on_goal_end(self, robot, goal_id, reached):
        """Continue after the end of a goal."""
        if goal_id != robot.goal_id or robot.goal is None:
            return                                  # an older goal, or already ended
        robot.goal = None
        if reached and robot.status != PARKING and robot.distance(robot.target) > REACHED_M:
            # Nav2 finished the replaced goal and reported it for the new one: send it again
            self.warn(f'{robot.name}: goal ended {robot.distance(robot.target):.2f} m too early, '
                      'sending it again')
            robot.status = IDLE
            return
        if robot.status in (PARKING, WAITING):
            if robot.status == PARKING or not reached:
                robot.status = IDLE             # a robot at its waiting point stays WAITING
            if not reached:
                robot.retry_at = self.now_s() + RETRY_WAIT_S
        elif robot.target in self.charger_points:
            if reached:
                robot.status = CHARGING
                robot.tries = 0
                self.log(f'{robot.name} charging ({robot.battery * 100.0:.0f}%)')
            else:
                robot.status = IDLE
                robot.target = None
                robot.tries += 1                # free_pose then takes the other charger
                robot.retry_at = self.now_s() + RETRY_WAIT_S
                self.warn(f'{robot.name} failed to reach charger, retrying')
        elif reached:
            self.work(robot)
        else:
            self.fail(robot, 'Nav2 did not reach the goal')

    def work(self, robot):
        """Take or leave the box of the current task."""
        robot.status = WORKING
        robot.work_started = self.clock_s()
        self.send_work(robot)

    def send_work(self, robot):
        """Ask the grasp node; a repeated request keeps its start time, the first answer counts."""
        box = robot.tasks[0]
        if box.state == CARRIED:
            client, request = self.detach_client, DetachBox.Request()
            if box.slot is None:
                request.place = 'door'
            else:
                request.place, request.level = self.state.slots[box.slot]
        else:
            client, request = self.attach_client, AttachBox.Request()
        request.robot = robot.name
        request.started_s = robot.work_started
        request.order_id, request.box_index = box.order_id, box.box_index
        robot.work_s = self.now_s()
        client.call_async(request).add_done_callback(
            partial(self.on_work_done, robot, robot.work_started, box))

    def on_work_done(self, robot, started, box, future):
        """Update the state after the grasp service answered."""
        if started != robot.work_started or robot.status != WORKING:
            return                                  # late answer of a request that already ended
        answer = future.result()
        if not answer.success:
            self.fail(robot, answer.message)
            return
        self.log(answer.message)
        robot.status = IDLE
        robot.target = None
        robot.tries = 0
        if box.state != CARRIED:
            self.state.box_taken(box)
            return
        if box.slot is None:
            self.state.box_at_door(box)
        else:
            self.state.box_stored(box, self.now_s())
        robot.tasks.popleft()
        robot.banned.clear()

    def fail(self, robot, reason):
        """Try again after a short wait; after MAX_TRIES on a shelf, change the slot."""
        robot.status = IDLE
        robot.tries += 1
        robot.retry_at = self.now_s() + RETRY_WAIT_S
        self.warn(f'{robot.name} failed (try {robot.tries}): {reason}')
        if not robot.tasks:
            robot.target = None
            return
        box = robot.tasks[0]
        if robot.tries >= MAX_TRIES and box.state == CARRIED and box.slot is not None:
            self.change_shelf(robot, box)

    def change_shelf(self, robot, box):
        """Give the box a slot on another shelf."""
        shelf = self.state.slots[box.slot][0]
        robot.banned |= {k for k, (name, _) in enumerate(self.state.slots) if name == shelf}
        slot = self.policy.choose_slot(self.state, box, robot.banned)
        if slot is None:
            robot.banned.clear()
            self.warn(f'{robot.name}: no other free slot, it keeps {shelf}')
            return
        self.state.change_slot(box, slot)
        robot.target = None
        robot.tries = 0
        self.warn(f'{robot.name}: {shelf} not reachable, new slot on {self.state.slots[slot][0]}')


def main():
    """Run the node until Ctrl+C."""
    rclpy.init()
    node = BrainNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
