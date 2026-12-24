"""M17: tests of rule_policy.py and warehouse_grid.py."""

import pytest
from test_warehouse_state import make_state
from warehouse_brain.rule_policy import RulePolicy
from warehouse_brain.warehouse_grid import WarehouseGrid

PARKING = {'robot1': (6, 8), 'robot2': (7, 8), 'robot3': (8, 8)}


def make_policy():
    """Build the state, the grid and the policy."""
    state, grid = make_state(), WarehouseGrid()
    return state, grid, RulePolicy(grid, state.slots)


def test_same_slots_and_costs_as_grid_baseline():
    """The slot numbers and their costs equal the ones of the grid env."""
    pytest.importorskip('gymnasium')
    from ai.baselines.rule_baseline import RuleBaseline
    from ai.envs.warehouse_env_v3 import WarehouseEnvV3
    state, _, policy = make_policy()
    env = WarehouseEnvV3()
    assert [f'shelf_{x}_{y}' for x, y in env.slots] == [name for name, _ in state.slots[::2]]
    assert policy.slot_cost == RuleBaseline(env).slot_cost


def test_nearest_robot_then_the_free_one():
    """The nearest robot takes the first box, a free one takes the second."""
    state, _, policy = make_policy()
    state.reveal_events(160.0)

    kind, first = state.next_decision()
    robot, slot = policy.choose(state, kind, first, {r: (c, []) for r, c in PARKING.items()})
    assert robot == 'robot1'
    state.assign_store(first, slot, robot)

    kind, second = state.next_decision()
    tasks = {'robot1': [first], 'robot2': [], 'robot3': []}
    robot, other = policy.choose(
        state, kind, second, {r: (c, tasks[r]) for r, c in PARKING.items()})
    assert robot == 'robot2'
    assert other != slot


def test_banned_slot():
    """A slot that could not be reached is not chosen again."""
    state, _, policy = make_policy()
    best = policy.choose_slot(state, None)
    assert policy.choose_slot(state, None, banned=(best,)) != best


def test_cell_at():
    """A position gives its cell; a position inside a shelf gives a walkable neighbour."""
    _, grid, _ = make_policy()
    assert grid.cell_at(6.5, 8.5) == (6, 8)
    assert grid.cell_at(0.6, 5.4) == grid.pickup_cell == (0, 4 + 1)
    assert grid.cell_at(4.5, 4.5) in grid.walkable
