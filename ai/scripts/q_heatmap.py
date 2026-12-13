"""Q-value heat map of a trained model at one storage decision (task M15).

The model plays day `--seed` greedily; at its `--decision`-th storage decision the Q-map
(n_robots x floors channels) is drawn as one panel per (floor, robot). Only the shelf cells
are coloured: those are the cells where Q-values of storage actions are read. A full slot
(not allowed) is grey and crossed. Star = the model's choice, white circle = the rule
baseline's choice in the same state. One colour scale for all panels. The rest of the
warehouse is drawn in greys with letters (P pickup, D door, C charger, K keepout), so the
only colours in the image are Q-values.

Run from the repo root:
    python -m ai.scripts.q_heatmap --model ai/models/b16_g_a99s0_best.pt
    python -m ai.scripts.q_heatmap --model ... --seed 105 --decision 30
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

from ai.baselines.rule_baseline import RuleBaseline
from ai.envs.obs_variants import ENVS
from ai.envs.render_v2 import clock
from ai.scripts.inspect_checkpoints import load_agent

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "docs" / "results"
CMAP = colormaps["RdYlBu_r"]
FLOOR_NAMES = {0: "ground floor", 1: "upper floor"}
GREYS = {"wall": "#404040", "parking": "#d9d9d9"}            # every other cell: light grey
LETTERS = {"pickup": "P", "delivery_door": "D", "charger": "C", "keepout": "K"}


def go_to_decision(env, agent, seed, n):
    """Play day `seed` with the model until its n-th storage decision; return obs, info."""
    rng = np.random.default_rng(0)
    obs, info = env.reset(seed=seed)
    count = 0
    while True:
        if info["decision"] == "store":
            count += 1
            if count == n:
                return obs, info
        action = agent.act(obs, info["action_mask"], 0.0, rng)
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            raise SystemExit(f"day {seed} has only {count} storage decisions; use a smaller --decision")


def describe(env, action):
    robot, k = divmod(int(action), env.per_robot)
    (x, y), level = env._slot_of(k)
    return f"robot {robot} -> slot ({x},{y}) {FLOOR_NAMES.get(level, f'floor {level}')}"


def draw_base(ax, lay):
    """The warehouse in greys, with a letter on the special cells."""
    shades = ["#f2f2f2", GREYS["parking"], GREYS["wall"]]
    index = {"parking": 1, "wall": 2}
    image = [[index.get(lay.type_at(x, y), 0) for x in range(lay.width)] for y in range(lay.height)]
    ax.imshow(image, cmap=ListedColormap(shades), vmin=0, vmax=2, origin="lower")
    for y in range(lay.height):
        for x in range(lay.width):
            letter = LETTERS.get(lay.type_at(x, y))
            if letter:
                ax.text(x, y, letter, color="black", fontsize=9, ha="center", va="center", weight="bold")
    ax.set_xticks([v - 0.5 for v in range(lay.width + 1)], minor=True)
    ax.set_yticks([v - 0.5 for v in range(lay.height + 1)], minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5)
    ax.tick_params(which="both", length=0)
    ax.set_xticks([])
    ax.set_yticks([])


def draw(env, q_map, mask, net_action, base_action, title, path):
    levels, n_robots = env.levels, env.n_robots
    allowed = [a for a in np.flatnonzero(mask) if a % env.per_robot != env.pickup_k]
    values = [q_map[tuple(env.action_cells[a])] for a in allowed]
    norm = Normalize(vmin=min(values), vmax=max(values))

    lay = env.layout
    fig = Figure(figsize=(n_robots * lay.width * 0.42 + 1.5, levels * lay.height * 0.42 + 1.2),
                 layout="constrained")
    axes = fig.subplots(levels, n_robots, squeeze=False)
    for row in range(levels):
        level = levels - 1 - row                      # upper floor on top
        for r in range(n_robots):
            ax = axes[row][r]
            draw_base(ax, lay)
            ax.set_title(f"robot {r}, {FLOOR_NAMES.get(level, f'floor {level}')}", fontsize=10)
            for k in range(env.n_slot_levels):
                (x, y), lv = env._slot_of(k)
                if lv != level:
                    continue
                a = r * env.per_robot + k
                cell = (x - 0.5, y - 0.5)
                if mask[a]:
                    ax.add_patch(Rectangle(cell, 1, 1, facecolor=CMAP(norm(q_map[tuple(env.action_cells[a])])),
                                           edgecolor="black", linewidth=0.5, zorder=2))
                else:
                    ax.add_patch(Rectangle(cell, 1, 1, facecolor="#9e9e9e", edgecolor="black",
                                           hatch="xx", linewidth=0.5, zorder=2))
                if a == net_action:
                    ax.plot(x, y, marker="*", markersize=16, color="black", zorder=4)
                if a == base_action:
                    ax.add_patch(Circle((x, y), 0.42, fill=False, edgecolor="white", linewidth=2.2, zorder=3))
            for i, robot in enumerate(env.robots):
                rx, ry = robot["pos"]
                ax.add_patch(Circle((rx, ry), 0.3, color="black" if i == r else "#757575", zorder=5))
                ax.text(rx, ry, str(i), color="white", fontsize=7, ha="center", va="center",
                        weight="bold", zorder=6)

    fig.suptitle(title, fontsize=11)
    fig.colorbar(ScalarMappable(norm=norm, cmap=CMAP), ax=axes, shrink=0.8,
                 label="Q-value (allowed slots)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def main():
    parser = argparse.ArgumentParser(description="Q-value heat map at one storage decision (M15)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--decision", type=int, default=10, help="n-th storage decision of the day")
    parser.add_argument("--out", help="output PNG (default: docs/results/q_heatmap_<model>_day<seed>_store<n>.png)")
    args = parser.parse_args()

    cfg = torch.load(args.model, map_location="cpu")["config"]
    env_kwargs = {"config_path": REPO_ROOT / cfg["env_config"]} if cfg.get("env_config") else {}
    env = ENVS[cfg["env"]](**env_kwargs)
    agent, _ = load_agent(args.model, env)

    obs, info = go_to_decision(env, agent, args.seed, args.decision)
    mask = info["action_mask"]
    with torch.no_grad():
        q_map = agent.online(torch.as_tensor(obs).unsqueeze(0))[0].numpy()
    net_action = agent.act(obs, mask, 0.0, np.random.default_rng(0))
    base_action = RuleBaseline(env)(obs, info)

    same = "same choice" if net_action == base_action else "different choice"
    title = (f"{Path(args.model).stem}   day {args.seed}   storage decision {args.decision}   "
             f"time {clock(env.t)}\n"
             f"model (star): {describe(env, net_action)}    "
             f"baseline (white circle): {describe(env, base_action)}    [{same}]")
    stem = Path(args.model).stem
    path = Path(args.out) if args.out else OUT_DIR / f"q_heatmap_{stem}_day{args.seed}_store{args.decision}.png"
    draw(env, q_map, mask, net_action, base_action, title, path)
    print(f"{same}: model {describe(env, net_action)}; baseline {describe(env, base_action)}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()