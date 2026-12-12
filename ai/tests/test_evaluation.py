"""Sanity test for A8 evaluation script using a temporary checkpoint."""
import tempfile
from pathlib import Path

import torch

from ai.agents.dqn_agent import DQNAgent
from ai.envs.warehouse_env_v3 import WarehouseEnvV3
from ai.evaluation.evaluate import evaluate


def test_evaluate_creates_table_and_plots():
    env = WarehouseEnvV3()
    agent = DQNAgent(env, hidden=32, dilations=(1, 2, 4, 8))
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        model_path = tmp_path / "test_model.pt"
        torch.save(
            {
                "config": {"network": {"hidden": 32, "dilations": (1, 2, 4, 8)}},
                "model": agent.online.state_dict(),
            },
            model_path,
        )
        out_dir = tmp_path / "results"
        csv_path = tmp_path / "eval.csv"
        rule_rows, rl_rows = evaluate(
            env_name="v3",
            model_path=model_path,
            seeds=[100, 101],
            out_dir=out_dir,
            csv_path=csv_path,
        )
        assert len(rule_rows) == 2 and len(rl_rows) == 2
        assert csv_path.exists()
        assert (out_dir / "comparison_v3.md").exists()
        assert (out_dir / "reward_and_prep_v3.png").exists()
        assert (out_dir / "metrics_summary_v3.png").exists()


if __name__ == "__main__":
    test_evaluate_creates_table_and_plots()
    print("all checks passed")
