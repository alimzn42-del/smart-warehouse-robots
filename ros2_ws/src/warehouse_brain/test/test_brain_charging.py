"""A6: unit tests for charging behaviour inside BrainNode."""

from types import SimpleNamespace

from test_warehouse_state import make_state
from warehouse_brain.brain_node import (
    BrainNode,
    CHARGING,
    GOING,
    IDLE,
    PARKING,
    read_yaml,
    Robot,
)
from warehouse_brain.rule_policy import RulePolicy
from warehouse_brain.warehouse_grid import ENV_CONFIG, WarehouseGrid
from warehouse_brain.warehouse_state import CARRIED
import yaml

CHARGER_1 = {'x': 7.5, 'y': 1.5, 'yaw': -1.57}
CHARGER_2 = {'x': 8.5, 'y': 1.5, 'yaw': -1.57}


def make_fake_brain():
    """Build a minimal BrainNode without ROS init or Nav2."""
    node = BrainNode.__new__(BrainNode)
    node.grid = WarehouseGrid()
    node.state = make_state()
    node.policy = RulePolicy(node.grid, node.state.slots)
    node.places = {'charger': [CHARGER_1, CHARGER_2]}
    node.charger_points = {(7.5, 1.5), (8.5, 1.5)}
    node.locks = {}
    node.low_battery = 20.0
    node.charge_until = 95.0
    node.charge_per_second = 2.0
    node.sent_goals = []
    node.logs = []
    node._now = 10.0
    node.now_s = lambda: node._now
    node.log = node.logs.append
    node.warn = node.logs.append
    node.work = lambda robot: (_ for _ in ()).throw(AssertionError('work() must not run'))
    node.send_goal = lambda robot, pose, status: (
        setattr(robot, 'status', status),
        node.sent_goals.append((robot.name, pose, status)),
    )
    r = Robot('robot1', {'x': 6.5, 'y': 8.5, 'yaw': 0.0}, SimpleNamespace())
    r.x, r.y = 6.5, 8.5
    node.robots = {'robot1': r}
    return node, r


def test_failed_drive_to_charger_does_not_crash():
    """A failed charger goal retries without touching robot.tasks."""
    node, r = make_fake_brain()
    r.status = GOING
    r.target = (7.5, 1.5)
    r.goal_id = 1
    r.goal = CHARGER_1
    node.on_goal_end(r, 1, reached=False)
    assert r.status == IDLE
    assert r.target is None
    assert r.retry_at == 15.0


def test_low_battery_with_queued_tasks_goes_charge():
    """Between tasks, low battery sends the robot to charge and keeps its queue."""
    node, r = make_fake_brain()
    node.state.reveal_events(160.0)
    _, box = node.state.next_decision()
    r.tasks.append(box)
    r.status = PARKING
    r.battery = 0.15
    node.drive(r, 10.0)
    assert r.status == GOING
    assert r.target in node.charger_points
    assert len(r.tasks) == 1


def test_low_battery_while_carrying_does_not_charge():
    """A robot carrying a box finishes delivery before going to charge."""
    node, r = make_fake_brain()
    box = SimpleNamespace(state=CARRIED, slot=None)
    r.tasks.append(box)
    r.status = IDLE
    r.battery = 0.10
    node.places['door'] = [{'x': 14.5, 'y': 5.5, 'yaw': 0.0}]
    node.wait_poses = {}
    node.drive(r, 10.0)
    assert r.target != (7.5, 1.5)
    assert r.target != (8.5, 1.5)


def test_leaves_charger_only_at_charge_until():
    """Charging robot stays below charge_until and leaves at charge_until."""
    node, r = make_fake_brain()
    r.status = CHARGING
    r.target = (7.5, 1.5)
    r.battery = 0.80
    node.drive(r, 10.0)
    assert r.status == CHARGING
    assert r.target == (7.5, 1.5)

    r.battery = 0.95
    node.drive(r, 10.0)
    assert r.status == IDLE
    assert r.target is None


def test_rule_policy_counts_charging_time():
    """Charging robot with remaining charge time loses to a closer free robot."""
    node, r1 = make_fake_brain()
    r1.x, r1.y = 7.5, 1.5
    r1.status = CHARGING
    r1.battery = 0.20  # needs 37.5 s more to reach 95%
    r3 = Robot('robot3', {'x': 8.5, 'y': 8.5, 'yaw': 0.0}, SimpleNamespace())
    r3.x, r3.y = 12.5, 5.5
    node.robots['robot3'] = r3

    node.state.reveal_events(160.0)
    kind, box = node.state.next_decision()
    view = {
        name: (node.grid.cell_at(r.x, r.y), list(r.tasks))
        for name, r in node.robots.items()
    }
    chosen, _ = node.policy.choose(node.state, kind, box, view, node.charging_info())
    assert chosen == 'robot3'


def test_failed_drive_tries_the_other_charger():
    """After a failed drive the other charger is next; reaching it resets the tries."""
    node, r = make_fake_brain()
    r.battery = 0.15
    node.drive(r, 10.0)
    first = r.target
    r.goal_id, r.goal = 1, CHARGER_1
    node.on_goal_end(r, 1, reached=False)
    node.drive(r, r.retry_at)
    assert r.target in node.charger_points
    assert r.target != first

    r.x, r.y = r.target
    r.goal_id, r.goal = 2, CHARGER_2
    node.on_goal_end(r, 2, reached=True)
    assert r.status == CHARGING
    assert r.tries == 0


def test_charging_info_counts_a_robot_that_waits_for_a_charger():
    """Low battery and no free charger: the charging time still counts."""
    node, r = make_fake_brain()
    r.battery = 0.15
    node.locks = {point: 'robot2' for point in node.charger_points}
    node.drive(r, 10.0)
    assert r.status == IDLE
    extra_s, start = node.charging_info()['robot1']
    assert extra_s > 40.0               # 80 % at 2 % per second, plus the drive
    assert start in {(7, 1), (8, 1)}

    r.tasks.append(SimpleNamespace(state=CARRIED, slot=None))
    assert node.charging_info() == {}   # with a box it finishes the task first


def test_battery_numbers_match_the_training_env():
    """The robots charge with the numbers of the env that trained the model."""
    with open(ENV_CONFIG, encoding='utf-8') as f:
        trained = yaml.safe_load(f)['robots']['battery']
    assert read_yaml('warehouse_battery', 'battery.yaml') == trained
