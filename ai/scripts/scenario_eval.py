"""Score one player on the L1 scenarios (calm, normal, crushing, mix).

Run from the repo root:
    python -m ai.scripts.scenario_eval                         # rule baseline, choice days
    python -m ai.scripts.scenario_eval --player random
    python -m ai.scripts.scenario_eval --model ai/models/x.pt  # a trained DQN or PPO model
    python -m ai.scripts.scenario_eval --split test ...        # final test days (once per model)
Writes ai/results/scenarios/<player>_<split>.csv (one row per day) and prints the means.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ai.agents.ppo_agent import PPOAgent
from ai.baselines.rule_baseline import RuleBaseline
from ai.evaluation.scenarios import REPO_ROOT, SCENARIOS, evaluate
from ai.scripts.inspect_checkpoints import load_agent

OUT_DIR = REPO_ROOT / "ai" / "results" / "scenarios"


def random_player(env):
    rng = np.random.default_rng(0)
    return lambda obs, info: int(rng.choice(np.flatnonzero(info["action_mask"])))


def dqn_player(path):
    def make(env):
        agent, _ = load_agent(path, env)
        rng = np.random.default_rng(0)
        return lambda obs, info: agent.act(obs, info["action_mask"], 0.0, rng)
    return make


def ppo_player(ckpt):
    def make(env):
        net = ckpt["config"]["network"]
        agent = PPOAgent(env, net["hidden"], net["dilations"], network=net)
        agent.net.load_state_dict(ckpt["model"])
        rng = np.random.default_rng(0)
        return lambda obs, info: agent.act(obs, info["action_mask"], rng, greedy=True)
    return make


def main():
    parser = argparse.ArgumentParser(description="Score a player on the L1 scenarios")
    parser.add_argument("--player", choices=["rule", "random"], default="rule")
    parser.add_argument("--model", help="trained DQN or PPO model (.pt); overrides --player")
    parser.add_argument("--split", choices=["choice", "test"], default="choice")
    args = parser.parse_args()

    if args.model:
        ckpt = torch.load(args.model, map_location="cpu")
        env_name, name = ckpt["config"]["env"], Path(args.model).stem
        make_player = ppo_player(ckpt) if "ppo" in ckpt["config"] else dqn_player(args.model)
    else:
        env_name, name = "v3", args.player
        make_player = RuleBaseline if args.player == "rule" else random_player

    results = evaluate(env_name, make_player, args.split)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}_{args.split}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "day_type", "seed", "reward"])
        for scenario in SCENARIOS:
            for day_type, seed, reward in results[scenario]:
                writer.writerow([scenario, day_type, seed, round(reward, 2)])

    print(f"{name}, {args.split} days, env {env_name}")
    for scenario in SCENARIOS:
        rewards = [r for _, _, r in results[scenario]]
        print(f"  {scenario:9} mean {np.mean(rewards):9.2f}   ({len(rewards)} days)")
    print(f"saved {out}")


if __name__ == "__main__":
    main()