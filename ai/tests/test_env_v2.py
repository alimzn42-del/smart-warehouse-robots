"""Checks of the grid env v2 (task M13): full episodes with several robots.

Run from the repo root:
    python -m ai.tests.test_env_v2
or with pytest:
    pytest ai/tests/test_env_v2.py
"""
import tempfile
from pathlib import Path

import numpy as np
import yaml

from ai.envs.warehouse_env_v2 import DEFAULT_CONFIG_PATH, WarehouseEnvV2

SEEDS = range(5)


def _env(retrieval_policy="rl"):
    """Env with the default config, except the retrieval policy."""
    with open(DEFAULT_CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["retrieval_policy"] = retrieval_policy
    tmp = Path(tempfile.mkdtemp()) / "env_v2.yaml"
    tmp.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return WarehouseEnvV2(config_path=tmp)


def _check_state(env):
    """Invariants that must hold at every decision."""
    boxes = [id(b) for b in env.slot_box if b is not None]
    assert len(boxes) == len(set(boxes)), "a box sits on two slot levels"
    for r, robot in enumerate(env.robots):
        assert env.layout.type_at(*robot["pos"]) != "wall", f"robot {r} is in a wall"
    for cell, r in env.locks.items():
        robot = env.robots[r]
        assert robot["pos"] == cell and robot["plan"] and robot["plan"][0][2] is not None, \
            f"lock on {cell} held by robot {r}, which is not working there"
    owners = list(env.park_owner.values())
    assert len(owners) == len(set(owners)), "a robot reserved two parking cells"


def _run_episode(env, seed):
    """Random policy over the allowed actions until the episode ends."""
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    total_reward, decisions = 0.0, {"store": 0, "door": 0}
    while True:
        assert env.observation_space.contains(obs), "observation outside its space"
        mask = info["action_mask"]
        assert mask.shape == (env.n_actions,) and mask.sum() >= 1, "no allowed action"
        _check_state(env)
        decisions[info["decision"]] += 1
        action = int(rng.choice(np.flatnonzero(mask)))
        obs, reward, terminated, truncated, info = env.step(action)
        assert reward <= 0.0, "the reward is a cost, it can never be positive"
        total_reward += reward
        if terminated or truncated:
            return terminated, total_reward, decisions, info


def test_spaces():
    env = _env()
    per_robot = len(env.slots) * env.levels + 1
    assert env.action_space.n == env.n_robots * per_robot
    assert env.observation_space.shape == (len(env.channel_names),
                                           env.layout.height, env.layout.width)
    assert env.action_cells.shape == (env.n_actions, 3)
    assert env.action_cells[:, 0].max() == env.n_q_channels - 1


def test_action_cells_point_at_the_right_cell():
    env = _env()
    for a, (q, y, x) in enumerate(env.action_cells):
        robot, k = divmod(a, env.per_robot)
        if k == env.pickup_k:
            assert (x, y) == env.pickup_cell
        else:
            (sx, sy), level = env._slot_of(k)
            assert (x, y) == (sx, sy) and q == robot * env.levels + level


def test_full_episodes():
    for policy in ("rl", "rule"):
        env = _env(policy)
        for seed in SEEDS:
            terminated, total, decisions, info = _run_episode(env, seed)
            if policy == "rule":
                assert decisions["door"] == 0, "rule retrieval must not ask door decisions"
            print(f"{policy:4s} seed {seed}: terminated={terminated} "
                  f"reward={total:9.2f} store={decisions['store']:3d} "
                  f"door={decisions['door']:3d} "
                  f"delivered={info['orders_delivered']}/{info['orders_total']} "
                  f"time={info['time_s']:5d}s robot_wait_s={info['robot_wait_s']}")


if __name__ == "__main__":
    test_spaces()
    test_action_cells_point_at_the_right_cell()
    test_full_episodes()
    print("all checks passed")