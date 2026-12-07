"""Regression check for B13: the metrics recording must not change env v2 behaviour.

Replays the reference run (ai/tests/data/env_v2_reference.json, recorded on the
env before the B13 changes) and checks that every step gives the same result.

Run from the repo root:
    python -m ai.tests.test_env_v2_reference
or with pytest:
    pytest ai/tests/test_env_v2_reference.py
"""
import json

from ai.envs.warehouse_env_v2 import WarehouseEnvV2
from ai.tests.make_env_v2_reference import REFERENCE_PATH, first_allowed_action

KEYS = ("action", "reward", "terminated", "truncated", "time_s")


def _load_reference():
    with open(REFERENCE_PATH, encoding="utf-8") as f:
        return json.load(f)


def _replay(seed, n_steps):
    """Replay one reference day; yield each step's result and the last info."""
    env = WarehouseEnvV2()
    _, info = env.reset(seed=seed)
    for _ in range(n_steps):
        action = first_allowed_action(info)
        _, reward, terminated, truncated, info = env.step(action)
        yield {"action": action, "reward": float(reward), "terminated": bool(terminated),
               "truncated": bool(truncated), "time_s": int(info["time_s"])}, info


def test_same_behaviour_as_reference():
    for seed, ref_steps in _load_reference().items():
        for i, (now, _) in enumerate(_replay(int(seed), len(ref_steps))):
            for key in KEYS:
                assert now[key] == ref_steps[i][key], (
                    f"seed {seed}, step {i}: {key} is {now[key]!r}, "
                    f"reference {ref_steps[i][key]!r}")


def test_episode_records():
    for seed, ref_steps in _load_reference().items():
        *_, (now, info) = _replay(int(seed), len(ref_steps))
        rec = info["episode_records"]
        for box in rec["boxes"]:
            if box["stored_s"] is not None:
                assert box["route"] == "shelf" and box["stored_s"] >= box["arrived_s"], box
        for order in rec["orders"]:
            if order["delivered_s"] is not None:
                assert order["delivered_s"] >= order["customer_s"], order
            elif now["terminated"]:
                raise AssertionError(f"seed {seed}: day terminated with an undelivered order")
        assert rec["seconds"] == rec["end_time_s"]
        assert 0 <= rec["backlog_max"] <= rec["backlog_sum"] or rec["backlog_sum"] == 0
        assert sum(rec["robot_distance"]) > 0


if __name__ == "__main__":
    test_same_behaviour_as_reference()
    print("same behaviour as reference: passed")
    test_episode_records()
    print("episode records: passed")