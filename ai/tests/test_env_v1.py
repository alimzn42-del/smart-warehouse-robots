"""Checks for the grid env v1 (task B8). Run from the repo root:
    python3 -m ai.tests.test_env_v1
"""
import json

import numpy as np
from gymnasium.utils.env_checker import check_env

from ai.envs.warehouse_env import REPO_ROOT, WarehouseEnv

EXAMPLE = REPO_ROOT / "shared" / "order_generator" / "examples" / "valid_example.json"


def run_day(env, rng, seed=None, options=None):
    """Play one day with random allowed actions; return (decisions, end, info)."""
    obs, info = env.reset(seed=seed, options=options)
    decisions, terminated, truncated = 0, False, False
    while not (terminated or truncated):
        action = rng.choice(np.flatnonzero(info["action_mask"]))
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        decisions += 1
    return decisions, "terminated" if terminated else "truncated", info


def main():
    env = WarehouseEnv()
    check_env(env, skip_render_check=True)
    print("check_env passed")

    rng = np.random.default_rng(0)
    for seed in range(5):
        decisions, end, info = run_day(env, rng, seed=seed)
        print(f"day {seed}: {decisions} decisions, {end} at {info['time_s']} s, "
              f"orders {info['orders_delivered']}/{info['orders_total']}")

    with open(EXAMPLE, encoding="utf-8") as f:
        decisions, end, info = run_day(env, rng, options={"scenario": json.load(f)})
    print(f"contract example: {decisions} decisions, {end}, "
          f"orders {info['orders_delivered']}/{info['orders_total']}")
    assert (decisions, end, info["orders_delivered"]) == (2, "terminated", 1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()