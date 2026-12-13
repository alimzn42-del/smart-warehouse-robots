"""Run the rule baseline on several days and write the metrics CSV (task B13).

Run from the repo root:
    python -m ai.baselines.run_baseline
    python -m ai.baselines.run_baseline --seeds 20 --out ai/results/baseline_metrics.csv
    python -m ai.baselines.run_baseline --env v3      # env with batteries (A5)
"""
import argparse
from pathlib import Path

from ai.baselines.rule_baseline import RuleBaseline
from ai.envs.warehouse_env_v2 import WarehouseEnvV2
from ai.envs.warehouse_env_v3 import WarehouseEnvV3
from ai.metrics.episode_metrics import episode_metrics, write_csv

RESULTS_DIR = Path(__file__).resolve().parents[2] / "ai" / "results"
ENVS = {"v2": WarehouseEnvV2, "v3": WarehouseEnvV3}


def run_episode(env, player, seed):
    obs, info = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(player(obs, info))
        total += reward
        done = terminated or truncated
    return info["episode_records"], total, terminated


def main():
    parser = argparse.ArgumentParser(description="Rule baseline metrics on a grid env")
    parser.add_argument("--env", choices=sorted(ENVS), default="v2", help="grid env version")
    parser.add_argument("--seeds", type=int, default=10, help="number of days: seeds 0..N-1")
    parser.add_argument("--out", default=None,
                        help="CSV path (default: ai/results/baseline_metrics_<env>.csv)")
    args = parser.parse_args()
    out = args.out or str(RESULTS_DIR / f"baseline_metrics_{args.env}.csv")

    env = ENVS[args.env]()
    player = RuleBaseline(env)
    rows = []
    for seed in range(args.seeds):
        records, total, terminated = run_episode(env, player, seed)
        row = episode_metrics(records, "rule", seed, total, terminated)
        rows.append(row)
        print(f"seed {seed}: end={row['end']} reward={row['total_reward']} "
              f"prep_mean={row['prep_time_mean_s']}s "
              f"not_delivered={row['orders_not_delivered']}")
    write_csv(rows, out)
    print(f"env {args.env}, saved {out}")


if __name__ == "__main__":
    main()
