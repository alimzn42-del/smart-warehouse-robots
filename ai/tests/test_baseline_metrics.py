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


if __name__ == "__main__":
    test_metrics_agree_with_episode_end()
    print("metrics agree with episode end: passed")
    test_baseline_is_deterministic()
    print("baseline is deterministic: passed")