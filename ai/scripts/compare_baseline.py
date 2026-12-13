"""RL model vs rule baseline, day by day, on the same days (task B16).

Each day is played twice on the same env: by the rule baseline and by the model (ε = 0).
Printed per day: both rewards and the difference (model - baseline; positive = model better).
Then the mean of both, the mean difference and the number of days each side wins.
A paired comparison: one very hard day moves both sides, not only the mean of one.

Run from the repo root:
    python -m ai.scripts.compare_baseline --model ai/models/b16_f_s1_best.pt --seeds 0-19
    python -m ai.scripts.compare_baseline --model ai/models/b16_f_s1_best.pt --seeds 100-109   # final test
"""
import argparse

import numpy as np
import torch

from ai.baselines.rule_baseline import RuleBaseline
from ai.envs.obs_variants import ENVS
from ai.scripts.inspect_checkpoints import load_agent


def play_day(env, player, seed):
    """One day with player(obs, info) -> action. Returns the total reward."""
    obs, info = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(player(obs, info))
        total += reward
        done = terminated or truncated
    return total


def main():
    parser = argparse.ArgumentParser(description="Model vs rule baseline, day by day")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seeds", default="0-19", help="first-last, e.g. 0-19 or 100-109")
    parser.add_argument("--env-config", default=None, help="env YAML; default: the env's own")
    args = parser.parse_args()
    first, last = (int(x) for x in args.seeds.split("-"))

    cfg = torch.load(args.model, map_location="cpu")["config"]
    env = ENVS[cfg["env"]](**({"config_path": args.env_config} if args.env_config else {}))
    agent, _ = load_agent(args.model, env)
    rng = np.random.default_rng(0)          # unused at ε = 0; act() needs one
    rl = lambda obs, info: agent.act(obs, info["action_mask"], 0.0, rng)
    rule = RuleBaseline(env)

    diffs, base_all, rl_all = [], [], []
    print(f"{'day':>5} {'baseline':>10} {'model':>10} {'model-base':>11}")
    for seed in range(first, last + 1):
        b = play_day(env, rule, seed)
        m = play_day(env, rl, seed)
        base_all.append(b)
        rl_all.append(m)
        diffs.append(m - b)
        print(f"{seed:>5} {b:>10.2f} {m:>10.2f} {m - b:>+11.2f}")

    d = np.array(diffs)
    print(f"mean: baseline {np.mean(base_all):.2f}, model {np.mean(rl_all):.2f}, "
          f"difference {d.mean():+.2f}")
    print(f"days: model better {int((d > 0.5).sum())}, baseline better {int((d < -0.5).sum())}, "
          f"equal (within 0.5) {int((abs(d) <= 0.5).sum())}")


if __name__ == "__main__":
    main()