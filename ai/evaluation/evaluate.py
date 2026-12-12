"""Evaluate RL (DQN-CNN) vs Rule Baseline on the grid env (task A8).

Uses run_episode() and episode_metrics() from B13 so both players are
measured identically on the same seeds (100-109, matching M26-rl-demo).

Run from the repo root (with ~/rl_env active):
    python -m ai.evaluation.evaluate
    python -m ai.evaluation.evaluate --model ai/models/b16_dqn_best.pt --seeds 100 101
"""
import argparse
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ai.agents.dqn_agent import DQNAgent
from ai.baselines.rule_baseline import RuleBaseline
from ai.baselines.run_baseline import ENVS as BASELINE_ENVS, RESULTS_DIR, run_episode
from ai.envs.obs_variants import ENVS as OBS_ENVS

ENVS = {**BASELINE_ENVS, **OBS_ENVS}
from ai.metrics.episode_metrics import episode_metrics, write_csv

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = REPO_ROOT / "ai" / "models" / "b16_dqn_best.pt"
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "results"
DEFAULT_SEEDS = list(range(100, 110))


def load_rl_player(env, model_path, seed=0):
    """Load a trained B16 checkpoint and return a greedy (epsilon=0) player."""
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    net = ckpt["config"]["network"]
    agent = DQNAgent(env, net["hidden"], net["dilations"], device="cpu")
    agent.online.load_state_dict(ckpt["model"])
    agent.online.eval()
    rng = np.random.default_rng(seed)
    return lambda obs, info: agent.act(obs, info["action_mask"], 0.0, rng)


def _stats(rows, key):
    vals = [r.get(key) for r in rows if r.get(key) is not None]
    if not vals:
        return None, None
    mean = statistics.mean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return mean, std


def _fmt(mean, std, unit=""):
    if mean is None:
        return "—"
    return f"{mean:.2f} ± {std:.2f}{unit}"


def write_summary_md(rule_rows, rl_rows, out_path, env_name, model_path):
    seeds = [r["seed"] for r in rule_rows]
    n = len(seeds)
    seed_desc = f"{seeds[0]}..{seeds[-1]}" if seeds == list(range(seeds[0], seeds[0] + n)) else ", ".join(map(str, seeds))
    rule_term = sum(1 for r in rule_rows if r["end"] == "terminated")
    rl_term = sum(1 for r in rl_rows if r["end"] == "terminated")
    rule_undel = sum(r["orders_not_delivered"] for r in rule_rows)
    rl_undel = sum(r["orders_not_delivered"] for r in rl_rows)

    metrics = [
        ("Total reward (higher better)", "total_reward", ""),
        ("Orders total", "orders_total", ""),
        ("Boxes delivered directly", "boxes_direct", ""),
        ("Order prep time mean", "prep_time_mean_s", " s"),
        ("Order prep time max", "prep_time_max_s", " s"),
        ("Storage time mean", "storage_time_mean_s", " s"),
        ("Robot distance", "distance_cells", " cells"),
        ("Robot lock wait", "robot_wait_s", " s"),
        ("Pickup backlog mean", "backlog_mean", " boxes"),
        ("Pickup backlog max", "backlog_max", " boxes"),
        ("Day end time", "end_time_s", " s"),
    ]

    lines = [
        f"# Evaluation Results: RL vs Rule Baseline (`{env_name}`)",
        "",
        f"- **Seeds:** `{seed_desc}` ({n} days)",
        f"- **Model:** `{model_path}`",
        "",
        "## Summary (mean ± std across seeds)",
        "",
        "| Metric | Rule Baseline | RL (DQN-CNN) |",
        "|---|---|---|",
        f"| Terminated days | {rule_term} / {n} | {rl_term} / {n} |",
        f"| Orders not delivered (total) | {rule_undel} | {rl_undel} |",
    ]
    for label, key, unit in metrics:
        rm, rs = _stats(rule_rows, key)
        lm, ls = _stats(rl_rows, key)
        lines.append(f"| {label} | {_fmt(rm, rs, unit)} | {_fmt(lm, ls, unit)} |")

    lines += [
        "",
        "## Per-Seed Breakdown",
        "",
        "| Seed | Rule Reward | RL Reward | Rule Prep Mean (s) | RL Prep Mean (s) | Rule Wait (s) | RL Wait (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for rr, lr in zip(rule_rows, rl_rows):
        lines.append(
            f"| {rr['seed']} | {rr['total_reward']:.2f} | {lr['total_reward']:.2f} "
            f"| {rr['prep_time_mean_s']} | {lr['prep_time_mean_s']} "
            f"| {rr['robot_wait_s']} | {lr['robot_wait_s']} |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_results(rule_rows, rl_rows, out_dir, env_name):
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [r["seed"] for r in rule_rows]
    x = np.arange(len(seeds))
    w = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    b0_r = axes[0].bar(x - w / 2, [r["total_reward"] for r in rule_rows], w, label="Rule Baseline", color="#5c6bc0")
    b0_l = axes[0].bar(x + w / 2, [r["total_reward"] for r in rl_rows], w, label="RL (DQN-CNN)", color="#ef5350")
    axes[0].bar_label(b0_r, fmt="%.0f", padding=3, fontsize=7, rotation=90)
    axes[0].bar_label(b0_l, fmt="%.0f", padding=3, fontsize=7, rotation=90)
    axes[0].margins(y=0.18)
    axes[0].set_title(f"Total Reward per Seed ({env_name})")
    axes[0].set_xlabel("Seed")
    axes[0].set_ylabel("Total Reward (higher is better)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(seeds)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    b1_r = axes[1].bar(x - w / 2, [r["prep_time_mean_s"] or 0 for r in rule_rows], w, label="Rule Baseline", color="#5c6bc0")
    b1_l = axes[1].bar(x + w / 2, [r["prep_time_mean_s"] or 0 for r in rl_rows], w, label="RL (DQN-CNN)", color="#ef5350")
    axes[1].bar_label(b1_r, fmt="%.0f", padding=3, fontsize=7, rotation=90)
    axes[1].bar_label(b1_l, fmt="%.0f", padding=3, fontsize=7, rotation=90)
    axes[1].margins(y=0.18)
    axes[1].set_title(f"Mean Order Prep Time per Seed ({env_name})")
    axes[1].set_xlabel("Seed")
    axes[1].set_ylabel("Prep Time (s, lower is better)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(seeds)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / f"reward_and_prep_{env_name}.png", dpi=150)
    plt.close(fig)

    panels = [
        ("Storage Time Mean (s)", "storage_time_mean_s"),
        ("Order Prep Time Mean (s)", "prep_time_mean_s"),
        ("Robot Lock Wait (s)", "robot_wait_s"),
        ("Total Distance (cells)", "distance_cells"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, (title, key) in zip(axes, panels):
        rm, rs = _stats(rule_rows, key)
        lm, ls = _stats(rl_rows, key)
        bars = ax.bar(["Rule", "RL"], [rm or 0, lm or 0], color=["#5c6bc0", "#ef5350"], width=0.55)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        ax.margins(y=0.15)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"metrics_summary_{env_name}.png", dpi=150)
    plt.close(fig)



def plot_table_png(rule_rows, rl_rows, out_dir, suffix):
    n = len(rule_rows)
    seeds = [r["seed"] for r in rule_rows]
    seed_desc = f"{seeds[0]}..{seeds[-1]}" if seeds == list(range(seeds[0], seeds[0] + n)) else ", ".join(map(str, seeds))
    rule_term = sum(1 for r in rule_rows if r["end"] == "terminated")
    rl_term = sum(1 for r in rl_rows if r["end"] == "terminated")
    rule_undel = sum(r["orders_not_delivered"] for r in rule_rows)
    rl_undel = sum(r["orders_not_delivered"] for r in rl_rows)

    metrics = [
        ("Total reward (higher better)", "total_reward", ""),
        ("Orders total", "orders_total", ""),
        ("Order prep time mean", "prep_time_mean_s", " s"),
        ("Order prep time max", "prep_time_max_s", " s"),
        ("Storage time mean", "storage_time_mean_s", " s"),
        ("Robot distance", "distance_cells", " cells"),
        ("Robot lock wait", "robot_wait_s", " s"),
        ("Pickup backlog mean", "backlog_mean", " boxes"),
        ("Pickup backlog max", "backlog_max", " boxes"),
        ("Day end time", "end_time_s", " s"),
    ]

    rows = [
        ["Terminated days", f"{rule_term} / {n}", f"{rl_term} / {n}"],
        ["Orders not delivered", str(rule_undel), str(rl_undel)],
    ]
    for label, key, unit in metrics:
        rm, rs = _stats(rule_rows, key)
        lm, ls = _stats(rl_rows, key)
        rows.append([label, _fmt(rm, rs, unit), _fmt(lm, ls, unit)])

    fig, ax = plt.subplots(figsize=(9.5, 0.45 * (len(rows) + 2.5)))
    ax.axis("off")
    ax.set_title(f"RL (DQN-CNN) vs Rule Baseline — {suffix} (seeds {seed_desc})",
                 fontsize=12, fontweight="bold", pad=12)

    tbl = ax.table(
        cellText=rows,
        colLabels=["Metric", "Rule Baseline", "RL (DQN-CNN)"],
        cellLoc="center",
        loc="center",
        colWidths=[0.42, 0.29, 0.29],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.0, 1.55)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        if r == 0:
            cell.set_facecolor("#3949ab")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#f6f8fa" if r % 2 == 1 else "white")
            if c == 0:
                cell.set_text_props(ha="left", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / f"table_{suffix}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate(env_name="v3", model_path=DEFAULT_MODEL, seeds=None,
             out_dir=DEFAULT_OUT_DIR, csv_path=None, env_config=None, tag=""):
    seeds = list(DEFAULT_SEEDS if seeds is None else seeds)
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    resolved_env = ckpt.get("config", {}).get("env", env_name)
    env = ENVS[resolved_env](**({"config_path": env_config} if env_config else {}))
    rule_player = RuleBaseline(env)
    rl_player = load_rl_player(env, model_path)

    rule_rows, rl_rows = [], []
    for seed in seeds:
        rec_r, tot_r, term_r = run_episode(env, rule_player, seed)
        row_r = episode_metrics(rec_r, "rule", seed, tot_r, term_r)
        rule_rows.append(row_r)

        rec_l, tot_l, term_l = run_episode(env, rl_player, seed)
        row_l = episode_metrics(rec_l, "rl", seed, tot_l, term_l)
        rl_rows.append(row_l)

        print(f"seed {seed}: rule reward={row_r['total_reward']:7.2f} prep={row_r['prep_time_mean_s']}s | "
              f"rl reward={row_l['total_reward']:7.2f} prep={row_l['prep_time_mean_s']}s")

    suffix = f"{env_name}_{tag}" if tag else env_name
    csv_out = Path(csv_path) if csv_path else RESULTS_DIR / f"eval_{suffix}.csv"
    write_csv(rule_rows + rl_rows, csv_out)

    out_dir = Path(out_dir)
    md_out = out_dir / f"comparison_{suffix}.md"
    write_summary_md(rule_rows, rl_rows, md_out, suffix, model_path)
    plot_results(rule_rows, rl_rows, out_dir, suffix)
    plot_table_png(rule_rows, rl_rows, out_dir, suffix)
    print(f"saved {csv_out}, {md_out}, and plots in {out_dir}")
    return rule_rows, rl_rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate RL vs Rule Baseline (A8)")
    parser.add_argument("--env", choices=sorted(ENVS), default="v3", help="grid env version")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="path to trained .pt checkpoint")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
                        help="seeds to evaluate (default: 100-109)")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="folder for table and plots")
    parser.add_argument("--csv", default=None, help="raw CSV output path")
    parser.add_argument("--env-config", default=None, help="optional env YAML override")
    parser.add_argument("--tag", default="", help="optional suffix for output files (e.g. crushing)")
    args = parser.parse_args()
    evaluate(args.env, Path(args.model), args.seeds, Path(args.out_dir), args.csv, args.env_config, args.tag)


if __name__ == "__main__":
    main()
