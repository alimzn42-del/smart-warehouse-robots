"""Run the rule baseline on several days and write the metrics CSV (task B13).

Run from the repo root:
    python -m ai.baselines.run_baseline
    python -m ai.baselines.run_baseline --seeds 20 --out ai/results/baseline_metrics.csv
"""
import argparse
from pathlib import Path

from ai.baselines.rule_baseline import RuleBaseline
from ai.envs.warehouse_env_v2 import WarehouseEnvV2
from ai.metrics.episode_metrics import episode_metrics, write_csv

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "ai" / "results" / "baseline_metrics.csv"


def run_episode(env, player, seed):
    obs, info = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(player(obs, info))
        total += reward
        done = terminated or truncated
    return info["episode_records"], total, terminated


def main():
    parser = argparse.ArgumentParser(description="Rule baseline metrics on grid env v2")
    parser.add_argument("--seeds", type=int, default=10, help="number of days: seeds 0..N-1")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="CSV path")
    args = parser.parse_args()

    env = WarehouseEnvV2()
    player = RuleBaseline(env)
    rows = []
    for seed in range(args.seeds):
        records, total, terminated = run_episode(env, player, seed)
        row = episode_metrics(records, "rule", seed, total, terminated)
        rows.append(row)
        print(f"seed {seed}: end={row['end']} reward={row['total_reward']} "
              f"prep_mean={row['prep_time_mean_s']}s "
              f"not_delivered={row['orders_not_delivered']}")
    write_csv(rows, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
