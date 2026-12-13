"""Look inside the saved DQN models (task M15): what each one does on the evaluation days.

Training saves one model per evaluation (checkpoints/day_XXX.pt next to the best model).
For each of them this script plays the evaluation days greedily (ε = 0) and counts which
robot takes each task and which shelf floor each stored box goes to. An eval reward drop
that comes with one robot left idle, or one floor taking almost every box, means the
greedy choice flipped to a fixed preference.

Run from the repo root:
    python -m ai.scripts.inspect_checkpoints                                   # b16_dqn.yaml
    python -m ai.scripts.inspect_checkpoints --config ai/results/m15_try.yaml
    python -m ai.scripts.inspect_checkpoints --model ai/models/b16_dqn_best.pt # one model only
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

from ai.agents.dqn_agent import DQNAgent
from ai.agents.q_network import decode_action
from ai.envs.obs_variants import ENVS

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_agent(path, env):
    """Saved model -> DQN agent with its weights, and the saved dictionary."""
    ckpt = torch.load(path, map_location="cpu")
    net = ckpt["config"]["network"]
    agent = DQNAgent(env, net["hidden"], net["dilations"], network=net)
    agent.online.load_state_dict(ckpt["model"])
    return agent, ckpt


def play(agent, env, seeds):
    """Greedy days: mean reward, tasks per robot, stored boxes per floor."""
    rng = np.random.default_rng(0)          # unused at ε = 0; act() needs one
    robots, floors, totals = Counter(), Counter(), []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        total, done = 0.0, False
        while not done:
            action = agent.act(obs, info["action_mask"], 0.0, rng)
            robot, _, floor = decode_action(action, env)
            robots[robot] += 1
            if floor is not None:            # None: direct delivery, no shelf
                floors[floor] += 1
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
        totals.append(total)
    return float(np.mean(totals)), robots, floors


def main():
    parser = argparse.ArgumentParser(description="What each saved DQN model does (M15)")
    parser.add_argument("--config", default=str(REPO_ROOT / "ai" / "configs" / "b16_dqn.yaml"),
                        help="training config: gives the model folder, the env and the eval days")
    parser.add_argument("--model", help="inspect only this model file (its saved config is used)")
    args = parser.parse_args()

    if args.model:
        paths = [Path(args.model)]
        cfg = torch.load(paths[0], map_location="cpu")["config"]
    else:
        cfg = yaml.safe_load(open(args.config))
        folder = (REPO_ROOT / cfg["output"]["model"]).parent / "checkpoints"
        paths = sorted(folder.glob("day_*.pt"))
    env = ENVS[cfg["env"]]()
    seeds = cfg["evaluation"]["seeds"]

    robot_cols = "".join(f"{f'robot {r}':>9}" for r in range(env.n_robots))
    print(f"{'day':>5}{'eval reward':>13}{robot_cols}{'upper floor':>13}")
    for path in paths:
        agent, ckpt = load_agent(path, env)
        reward, robots, floors = play(agent, env, seeds)
        tasks, boxes = sum(robots.values()), sum(floors.values())
        shares = "".join(f"{100 * robots[r] / tasks:8.0f}%" for r in range(env.n_robots))
        upper = 100 * floors[env.levels - 1] / boxes if boxes else 0.0
        print(f"{ckpt['episode']:>5}{reward:13.1f}{shares}{upper:12.0f}%")


if __name__ == "__main__":
    main()