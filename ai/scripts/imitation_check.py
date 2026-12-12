"""Imitation check (task B16, DQfD): how often the net makes the rule baseline's choice.

The baseline plays held-out days: seeds 6000-6019 by default (not the demos 5000-5099,
not the model choice 0-9, not the final test 100-109). At each decision the net's greedy
action is compared with the baseline's, robot and slot-level separately.
A different choice with the same baseline cost counts as a tie (as good for the baseline):
robot: same arrival time at the box; slot-level: same slot cost.

Run from the repo root:
    python -m ai.scripts.imitation_check --model ai/models/checkpoints/b16_dqfd_best/pretrained.pt
"""
import argparse

import numpy as np
import torch

from ai.baselines.rule_baseline import RuleBaseline
from ai.envs.obs_variants import ENVS
from ai.scripts.inspect_checkpoints import load_agent


def main():
    parser = argparse.ArgumentParser(description="Net vs rule baseline, decision by decision")
    parser.add_argument("--model", required=True)
    parser.add_argument("--days", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=6000)
    parser.add_argument("--env-config", default=None,
                        help="env YAML (e.g. ai/configs/env_v3_crushing.yaml); default: the env's own")
    args = parser.parse_args()

    cfg = torch.load(args.model, map_location="cpu")["config"]
    env = ENVS[cfg["env"]](**({"config_path": args.env_config} if args.env_config else {}))
    agent, _ = load_agent(args.model, env)
    player = RuleBaseline(env)
    e = env.unwrapped
    rng = np.random.default_rng(0)          # unused at ε = 0; act() needs one

    n = {"store": 0, "door": 0, "robot_same": 0, "robot_tie": 0,
         "slot_same": 0, "slot_tie": 0, "action_ok": 0}
    for day in range(args.days):
        obs, info = env.reset(seed=args.seed_start + day)
        done = False
        while not done:
            base = player(obs, info)
            net = agent.act(obs, info["action_mask"], 0.0, rng)
            rb, kb = divmod(base, e.per_robot)
            rn, kn = divmod(net, e.per_robot)
            store = info["decision"] == "store"
            targets = [e.pickup_cell] if store else player._box_cells(kb)

            robot_same = rn == rb
            robot_tie = not robot_same and player._arrival_s(rn, targets) == player._arrival_s(rb, targets)
            slot_same = kn == kb
            slot_tie = store and not slot_same and player.slot_cost[kn] == player.slot_cost[kb]

            n["store" if store else "door"] += 1
            n["robot_same"] += robot_same
            n["robot_tie"] += robot_tie
            if store:
                n["slot_same"] += slot_same
                n["slot_tie"] += slot_tie
            n["action_ok"] += (robot_same or robot_tie) and (slot_same or slot_tie)

            obs, _, terminated, truncated, info = env.step(base)   # the baseline drives the day
            done = terminated or truncated

    total = n["store"] + n["door"]
    pct = lambda x, d: f"{100 * x / d:5.1f}%" if d else "  -  "
    print(f"{total} decisions on {args.days} days (store {n['store']}, door {n['door']})")
    print(f"robot:        same {pct(n['robot_same'], total)}   "
          f"same or tie {pct(n['robot_same'] + n['robot_tie'], total)}")
    print(f"slot (store): same {pct(n['slot_same'], n['store'])}   "
          f"same or tie {pct(n['slot_same'] + n['slot_tie'], n['store'])}")
    print(f"whole action, ties counted as good: {pct(n['action_ok'], total)}")


if __name__ == "__main__":
    main()