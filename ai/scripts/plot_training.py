"""Training curves of the DQN agent (task M15).

Reads the training log written by ai/agents/train_dqn.py and draws three panels on one
x axis (training day): reward, loss, epsilon. The reward panel also shows the rule
baseline on the same evaluation days, so the gap between RL and baseline is visible.

Run from the repo root:
    python -m ai.scripts.plot_training                                   # ai/configs/b16_dqn.yaml
    python -m ai.scripts.plot_training --config ai/results/m15_try.yaml  # another training run
The figure is saved next to the log, as curves.png (or --out PATH).
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")              # draw to a file, no window
import matplotlib.pyplot as plt
import numpy as np
import yaml

from ai.baselines.rule_baseline import RuleBaseline
from ai.envs.obs_variants import ENVS

REPO_ROOT = Path(__file__).resolve().parents[2]
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"


def read_log(path):
    """Training log CSV -> one numpy array per column; empty cells become nan."""
    with open(path) as f:
        rows = list(csv.DictReader(f))

    def column(name):
        return np.array([float(r[name]) if r[name] != "" else np.nan for r in rows])

    return {name: column(name)
            for name in ("episode", "epsilon", "train_reward", "mean_loss", "eval_reward")}


def baseline_reward(env_name, seeds):
    """Mean reward per day of the rule baseline on the evaluation days."""
    env = ENVS[env_name]()
    player = RuleBaseline(env)
    totals = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(player(obs, info))
            total += reward
            done = terminated or truncated
        totals.append(total)
    return float(np.mean(totals))


def moving_average(values, window):
    """Mean of each `window` days in a row; the result is window - 1 values shorter."""
    return np.convolve(values, np.ones(window) / window, mode="valid")


def main():
    parser = argparse.ArgumentParser(description="Plot DQN training curves (M15)")
    parser.add_argument("--config", default=str(REPO_ROOT / "ai" / "configs" / "b16_dqn.yaml"),
                        help="training config: gives the log path, the env and the eval days")
    parser.add_argument("--out", help="image path (default: curves.png next to the log)")
    parser.add_argument("--window", type=int, default=10, help="days in the moving average")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    log_path = REPO_ROOT / cfg["output"]["log"]
    out = Path(args.out) if args.out else log_path.parent / "curves.png"
    log = read_log(log_path)
    base = baseline_reward(cfg["env"], cfg["evaluation"]["seeds"])
    day = log["episode"]

    fig, (ax_r, ax_l, ax_e) = plt.subplots(3, 1, figsize=(9, 8), sharex=True,
                                           height_ratios=[3, 1.3, 1])

    # Reward: training days (noisy, ε-greedy), their moving average, greedy evaluation, baseline.
    ax_r.plot(day, log["train_reward"], color=BLUE, alpha=0.25, linewidth=1,
              label="training day (with ε)")
    if len(day) >= args.window:
        ax_r.plot(day[args.window - 1:], moving_average(log["train_reward"], args.window),
                  color=BLUE, linewidth=2, label=f"training, mean of {args.window} days")
    has_eval = ~np.isnan(log["eval_reward"])
    ax_r.plot(day[has_eval], log["eval_reward"][has_eval], color=ORANGE, linewidth=2,
              marker="o", markersize=5, label="evaluation, ε = 0 (eval days)")
    ax_r.axhline(base, color=GRAY, linestyle="--", linewidth=1.5,
                 label=f"rule baseline, eval days ({base:.1f})")
    ax_r.set_ylabel("reward per day")
    ax_r.legend(loc="lower right", fontsize=8)

    ax_l.plot(day, log["mean_loss"], color=BLUE, linewidth=1.5)
    ax_l.set_ylabel("mean loss")

    ax_e.plot(day, log["epsilon"], color=BLUE, linewidth=1.5)
    ax_e.set_ylabel("ε")
    ax_e.set_xlabel("training day")

    for ax in (ax_r, ax_l, ax_e):
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"DQN training ({cfg['env']}, {len(day)} days)", fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()