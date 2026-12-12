# Evaluation (task A8)

Compares the trained RL agent (`DQN-CNN`) against `RuleBaseline` on `WarehouseEnvV3`.

## Protocol
- **Seeds:** `100..109` (10 unseen days, matching `ai/scripts/rl_demo.py` in `M26-rl-demo`; never used in training `1000+` or model selection `0..9`).
- **Policy:** greedy (`epsilon = 0.0`).
- **Metrics:** measured identically for both players via `run_episode()` (`ai/baselines/run_baseline.py`) and `episode_metrics()` (`ai/metrics/episode_metrics.py`).

## Run evaluation
From the repo root (with `~/rl_env` active):

    python -m ai.evaluation.evaluate --model ai/models/b16_dqn_best.pt

Outputs:
- `docs/results/comparison_v3.md` — summary (mean ± std) and per-seed breakdown
- `docs/results/reward_and_prep_v3.png` — per-seed total reward and mean prep time
- `docs/results/metrics_summary_v3.png` — aggregate metrics comparison
- `ai/results/eval_v3.csv` — raw per-episode CSV (gitignored)

## Run the check

    python -m ai.tests.test_evaluation
