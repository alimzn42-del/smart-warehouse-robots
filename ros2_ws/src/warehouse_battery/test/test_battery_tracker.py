"""Unit tests for BatteryTracker (task A6)."""

from warehouse_battery.battery_tracker import BatteryTracker


def make_tracker(**kwargs):
    """Build a tracker matching env_v3.yaml defaults."""
    return BatteryTracker(
        robot_names=['robot1', 'robot2'],
        charger_points=[(7.5, 1.5), (8.5, 1.5)],
        **kwargs,
    )


def test_drain_by_distance():
    """Moving 1 m drains drain_per_cell; battery clamps at 0."""
    t = make_tracker(drain_per_cell=0.5, start_battery=100.0)
    t.update_pose('robot1', 0.0, 0.0)
    t.update_pose('robot1', 1.0, 0.0)
    assert t.battery['robot1'] == 99.5
    assert t.battery['robot2'] == 100.0


def test_ignores_jitter_and_teleport():
    """Tiny pose noise and large jumps do not drain battery."""
    t = make_tracker(drain_per_cell=1.0, start_battery=50.0)
    t.update_pose('robot1', 1.0, 1.0)
    t.update_pose('robot1', 1.005, 1.0)   # jitter < 0.01 m
    t.update_pose('robot1', 10.0, 1.0)    # teleport > 2.0 m
    assert t.battery['robot1'] == 50.0


def test_charge_at_charger_and_clamp():
    """A robot parked on a charger gains charge_per_second up to max_capacity."""
    t = make_tracker(start_battery=90.0, charge_per_second=2.0, charge_until=95.0)
    t.update_pose('robot1', 7.5, 1.5)
    t.step_charge(3.0)
    assert t.charging['robot1'] is True
    assert t.battery['robot1'] == 96.0
    assert t.is_charged('robot1') is True
    t.step_charge(10.0)
    assert t.battery['robot1'] == 100.0
    assert t.is_full('robot1') is True


def test_no_charge_away_from_charger():
    """A robot away from chargers does not charge."""
    t = make_tracker(start_battery=15.0, low_threshold=20.0)
    t.update_pose('robot1', 5.0, 5.0)
    t.step_charge(5.0)
    assert t.charging['robot1'] is False
    assert t.battery['robot1'] == 15.0
    assert t.is_low('robot1') is True


def test_robots_are_independent():
    """One robot charging does not affect another robot's battery."""
    t = make_tracker(start_battery=50.0, charge_per_second=2.0)
    t.update_pose('robot1', 7.5, 1.5)
    t.update_pose('robot2', 6.5, 8.5)
    t.step_charge(5.0)
    assert t.battery['robot1'] == 60.0
    assert t.battery['robot2'] == 50.0


def test_slow_robot_drains_battery():
    """20 m at 0.19 m/s sampled at 20 Hz still drains 10% (0.5%/m)."""
    t = make_tracker(drain_per_cell=0.5, start_battery=100.0)
    step = 0.19 / 20.0
    x = 0.0
    t.update_pose('robot1', x, 0.0)
    while x < 20.0:
        x += step
        t.update_pose('robot1', x, 0.0)
    assert abs((100.0 - t.battery['robot1']) - 10.0) < 0.05


def test_teleport_resets_anchor_position():
    """After a large jump, normal driving continues draining normally."""
    t = make_tracker(drain_per_cell=1.0, start_battery=50.0)
    t.update_pose('robot1', 0.0, 0.0)
    t.update_pose('robot1', 10.0, 0.0)   # jump > max_move_m: no drain, updates pos
    assert t.battery['robot1'] == 50.0
    t.update_pose('robot1', 11.0, 0.0)   # 1 m normal move after jump
    assert t.battery['robot1'] == 49.0
