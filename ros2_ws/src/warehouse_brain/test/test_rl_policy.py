"""B20: tests of rl_policy.py with the exported model."""

from pathlib import Path

import numpy as np
import pytest
from test_warehouse_state import make_state
from warehouse_brain.rl_policy import RLPolicy
from warehouse_brain.warehouse_grid import WarehouseGrid

MODEL = Path(__file__).resolve().parents[1] / 'config' / 'rl_policy.npz'
PARKING = {'robot1': (6, 8), 'robot2': (7, 8), 'robot3': (8, 8)}


def test_choice_is_allowed():
    """The model gives a known robot and a free slot."""
    state, grid = make_state(), WarehouseGrid()
    policy = RLPolicy(grid, state.slots, 3, MODEL)
    state.reveal_events(160.0)
    kind, box = state.next_decision()
    robot, slot = policy.choose(state, kind, box, {r: (c, []) for r, c in PARKING.items()})
    assert robot in PARKING
    assert slot in state.free_slots()


def test_model_must_fit():
    """Other robots, another map or other slots stop the start."""
    state, grid = make_state(), WarehouseGrid()
    for n_robots in (2, 4):
        with pytest.raises(ValueError, match='robots'):
            RLPolicy(grid, state.slots, n_robots, MODEL)
    with pytest.raises(ValueError, match='layout'):
        RLPolicy(grid, state.slots[::-1], 3, MODEL)
    grid.layout.cells['wall'].pop()
    with pytest.raises(ValueError, match='layout'):
        RLPolicy(grid, state.slots, 3, MODEL)


def test_same_observation_as_training_env():
    """The first picture of a day equals the one of the training env."""
    pytest.importorskip('gymnasium')
    from ai.envs.obs_variants import ENVS
    from warehouse_brain.warehouse_state import WarehouseState
    env = ENVS['v3_arrival_log']()
    expected, _ = env.reset(seed=100)
    grid = WarehouseGrid()
    shelves = {f'shelf_{x}_{y}': {'cell': [x, y]} for x, y in env.slots}
    state = WarehouseState(env.scenario, shelves, env.levels, env.layout.delivery_door_capacity)
    state.reveal_events(env.t)
    kind, box = state.next_decision()
    policy = RLPolicy(grid, state.slots, 3, MODEL)
    observation = policy.observation(state, kind, box, {r: (c, []) for r, c in PARKING.items()})
    np.testing.assert_allclose(observation, expected, atol=1e-6)
