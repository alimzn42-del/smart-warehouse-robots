"""Checks of the rule baseline and the episode metrics (task B13).

Run from the repo root:
    python -m ai.tests.test_baseline_metrics
or with pytest:
    pytest ai/tests/test_baseline_metrics.py
"""
from ai.baselines.rule_baseline import RuleBaseline
from ai.baselines.run_baseline import run_episode
from ai.envs.warehouse_env_v2 import WarehouseEnvV2
from ai.metrics.episode_metrics import COLUMNS, episode_metrics

SEEDS = range(3)


def _row(seed):
    env = WarehouseEnvV2()
    records, total, terminated = run_episode(env, RuleBaseline(env), seed)
    return episode_metrics(records, "rule", seed, total, terminated)


def test_metrics_agree_with_episode_end():
    for seed in SEEDS:
        row = _row(seed)
        assert list(row) == COLUMNS, f"seed {seed}: row keys differ from COLUMNS"
        if row["end"] == "terminated":
            assert row["orders_not_delivered"] == 0, row
            assert row["boxes_not_stored"] == 0, row


def test_baseline_is_deterministic():
    for seed in SEEDS:
        assert _row(seed) == _row(seed), f"seed {seed}: two runs gave different rows"


def test_parking_robot_with_queued_work_is_busy():
    """Same-second decisions: a robot still walking to park but already given a task
    must not look free, or the baseline stacks every box of that second on it."""
    seen = 0
    for seed in SEEDS:
        env = WarehouseEnvV2()
        player = RuleBaseline(env)
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            e = env.unwrapped
            for r, robot in enumerate(e.robots):
                if robot["parking"] and robot["queue"]:
                    seen += 1
                    assert e._remaining_s(r) > 0, f"seed {seed}, t={e.t}: robot {r} looks free"
            obs, _, terminated, truncated, info = env.step(player(obs, info))
            done = terminated or truncated
    assert seen > 0, "the case never happened; the test no longer checks anything"


if __name__ == "__main__":
    test_metrics_agree_with_episode_end()
    print("metrics agree with episode end: passed")
    test_baseline_is_deterministic()
    print("baseline is deterministic: passed")
    test_parking_robot_with_queued_work_is_busy()
    print("parking robot with queued work is busy: passed")
