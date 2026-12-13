# Evaluation (task A8)

Compares the trained RL agent (`DQN-CNN`) against `RuleBaseline` on `WarehouseEnvV3`.

## Protocol
- **Seeds:** `100..109` (10 unseen days, matching `ai/scripts/rl_demo.py`; never used in training `1000+` or model selection `0..19`).
- **Policy:** greedy (`epsilon = 0.0`), auto-detecting the checkpoint's env variant (`v3_arrival_log`, etc.).
- **Metrics:** measured identically for both players via `run_episode()` (`ai/baselines/run_baseline.py`) and `episode_metrics()` (`ai/metrics/episode_metrics.py`).

## Run evaluation
From the repo root (with `~/rl_env` active):

    python -m ai.evaluation.evaluate --model ai/models/b16_g_a99s0_best.pt
    python -m ai.evaluation.evaluate --model ai/models/b16_g_a99s0_best.pt --env-config ai/configs/env_v3_crushing.yaml --tag crushing

Day-by-day paired comparison:

    python -m ai.scripts.compare_baseline --model ai/models/b16_g_a99s0_best.pt --seeds 100-109
    python -m ai.scripts.compare_baseline --model ai/models/b16_g_a99s0_best.pt --seeds 100-109 --env-config ai/configs/env_v3_crushing.yaml

Outputs go to `docs/results/` (`comparison_*.md`, `table_*.png`, `reward_and_prep_*.png`, `metrics_summary_*.png`) and raw CSVs go to `ai/results/` (gitignored).

## Run the check

    python -m ai.tests.test_evaluation
