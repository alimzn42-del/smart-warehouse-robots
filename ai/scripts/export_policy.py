"""Export the trained model for the ROS brain (task B20).

ROS has no torch, so the brain computes the network with numpy. This script writes the weights,
and the numbers of the env that the observation needs, to one .npz file. Then it plays full days
and checks at every decision that numpy picks the same action as torch.

Run from the repo root, in the AI environment:
    python -m ai.scripts.export_policy
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from ai.agents.q_network import QNetwork, action_q_values, masked
from ai.envs.obs_variants import ENVS

REPO_ROOT = Path(__file__).resolve().parents[2]
BRAIN = REPO_ROOT / "ros2_ws" / "src" / "warehouse_brain"
sys.path.insert(0, str(BRAIN))
from warehouse_brain.numpy_net import NumpyNet  # noqa: E402

DEFAULT_MODEL = REPO_ROOT / "ai" / "models" / "b16_g_a99s0_best.pt"
OUTPUT = BRAIN / "config" / "rl_policy.npz"
NEW_FILE = OUTPUT.with_name("rl_policy_new.npz")    # becomes OUTPUT only after the check
CHECK_SEEDS = (100, 101)            # two of the final test days


def export(net, ckpt, env):
    """Write the weights and the env numbers to NEW_FILE."""
    arrays = {
        "env": ckpt["config"]["env"],
        "dilations": np.array(ckpt["config"]["network"]["dilations"]),
        "action_cells": env.action_cells,           # action -> (Q channel, y, x)
        "channel_names": np.array(env.channel_names),
        "static_layers": env.static_layers,         # walls, shelves, pickup, door
        "time_norm_s": env.time_norm_s,             # scales of the number channels
        "coming_norm": env.coming_norm,
        "boxes_waiting_norm": env.boxes_waiting_norm,
        "customers_waiting_norm": env.customers_waiting_norm,
    }
    layers = [layer for layer in net.net if isinstance(layer, torch.nn.Conv2d)]
    for i, layer in enumerate(layers):
        arrays[f"weight_{i}"] = layer.weight.detach().numpy()
        arrays[f"bias_{i}"] = layer.bias.detach().numpy()
    np.savez(NEW_FILE, **arrays)


def check(net, env):
    """Play the check days with torch; compare the numpy answer at every decision."""
    numpy_net = NumpyNet(NEW_FILE)
    cells = torch.as_tensor(env.action_cells)
    decisions, different, worst = 0, 0, 0.0
    for seed in CHECK_SEEDS:
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            mask = info["action_mask"]
            with torch.no_grad():
                q = action_q_values(net(torch.as_tensor(obs)[None]), cells)
                action = int(masked(q, torch.as_tensor(mask)[None]).argmax())
            q_numpy = numpy_net.q_values(obs)
            decisions += 1
            different += int(np.where(mask == 1, q_numpy, -np.inf).argmax()) != action
            worst = max(worst, float(np.abs(q_numpy - q[0].numpy()).max()))
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
    print(f"decisions: {decisions}, different action: {different}, "
          f"largest Q difference: {worst:.6f}")
    return different == 0


def main():
    parser = argparse.ArgumentParser(description="Export the trained model for ROS (B20)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    args = parser.parse_args()

    ckpt = torch.load(args.model, map_location="cpu")
    cfg = ckpt["config"]
    env = ENVS[cfg["env"]]()
    net = QNetwork(env.observation_space.shape[0], env.n_q_channels,
                   cfg["network"]["hidden"], cfg["network"]["dilations"])
    net.load_state_dict(ckpt["model"])
    print(f"model: {Path(args.model).name}, env: {cfg['env']}, training day: {ckpt['episode']}, "
          f"eval reward: {ckpt['eval_reward']:.2f}")

    export(net, ckpt, env)
    if not check(net, env):
        NEW_FILE.unlink()
        raise SystemExit("FAILED: numpy and torch do not give the same decisions, "
                         f"{OUTPUT.name} is not changed")
    NEW_FILE.replace(OUTPUT)
    print("OK: numpy and torch give the same decisions")
    print(f"written: {OUTPUT.relative_to(REPO_ROOT)} ({OUTPUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
