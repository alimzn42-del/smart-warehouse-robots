"""RL demo for the Neural Networks course (task M26).

One command runs the same days twice, once with the rule baseline and once with the
RL agent, saves a side-by-side video of each day and prints the mean metrics of both.

Run from the repo root:
    python -m ai.scripts.rl_demo --model ai/models/b16_dqfd_arrival_best.pt   # trained model
    python -m ai.scripts.rl_demo --model ... --seeds 105                       # chosen days only
    python -m ai.scripts.rl_demo                                               # random stand-in
Both sides run in the env the model was trained in (its saved config); the rule baseline
does not read the observation, so the same day plays the same way.
Videos and the metrics CSV go to ai/results/demo/<model name>/ (or .../random/).
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from ai.agents.dqn_agent import DQNAgent
from ai.baselines.rule_baseline import RuleBaseline
from ai.envs.obs_variants import ENVS
from ai.metrics.episode_metrics import episode_metrics, write_csv

OUT_DIR = Path(__file__).resolve().parents[2] / "ai" / "results" / "demo"

# Mean table at the end: (CSV column, row name).
SUMMARY = [
    ("total_reward", "total reward"),
    ("orders_total", "orders"),
    ("orders_not_delivered", "orders not delivered"),
    ("boxes_direct", "boxes delivered directly"),
    ("prep_time_mean_s", "customer wait, mean (s)"),
    ("storage_time_mean_s", "storage time, mean (s)"),
    ("backlog_mean", "boxes at pickup, mean"),
    ("robot_wait_s", "robot wait (s)"),
    ("end_time_s", "day ends at (s)"),
]


class RandomPlayer:
    """Stand-in when no model is given: a random allowed action."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs, info):
        allowed = np.flatnonzero(info["action_mask"])
        return int(self.rng.choice(allowed))


class ModelPlayer:
    """The trained DQN model, greedy (ε = 0): the allowed action with the highest Q-value."""

    def __init__(self, env, ckpt):
        net = ckpt["config"]["network"]
        self.agent = DQNAgent(env, net["hidden"], net["dilations"])
        self.agent.online.load_state_dict(ckpt["model"])
        self.rng = np.random.default_rng(0)          # unused at ε = 0; act() needs one

    def __call__(self, obs, info):
        return self.agent.act(obs, info["action_mask"], 0.0, self.rng)


def label(frame, text):
    """The frame with a white band on top that names the player of this side."""
    band = Image.new("RGB", (frame.shape[1], 40), "white")
    ImageDraw.Draw(band).text((10, 5), text, fill="black", font=ImageFont.load_default(size=26))
    return np.vstack([np.asarray(band), frame])


def run_day(seed, video_path, env_class, rl_title, make_rl_player, fps=10):
    """Run day `seed` with both players side by side; save the video; return 2 metric rows."""
    sides = []
    for key, title, make_player in (
            ("rule", "rule baseline", RuleBaseline),
            ("rl", rl_title, make_rl_player)):
        env = env_class(render_mode="rgb_array_list")
        obs, info = env.reset(seed=seed)
        sides.append({"key": key, "title": title, "env": env, "player": make_player(env),
                      "obs": obs, "info": info, "reward": 0.0,
                      "done": False, "terminated": False,
                      "frames": env.render(), "last": None})

    writer = imageio.get_writer(video_path, fps=fps, macro_block_size=2)
    while True:
        # Write every frame number that both sides have (a finished side shows its last frame).
        while (all(s["frames"] or s["done"] for s in sides)
               and any(s["frames"] for s in sides)):
            pair = []
            for s in sides:
                if s["frames"]:
                    s["last"] = s["frames"].pop(0)
                pair.append(label(s["last"], s["title"]))
            writer.append_data(np.hstack(pair))

        running = [s for s in sides if not s["done"]]
        if not running:
            break
        s = min(running, key=lambda s: s["env"].t)     # the side whose clock is behind
        action = s["player"](s["obs"], s["info"])
        s["obs"], reward, terminated, truncated, s["info"] = s["env"].step(action)
        s["reward"] += reward
        s["done"] = terminated or truncated
        s["terminated"] = terminated
        s["frames"] += s["env"].render()
    writer.close()

    rows = []
    for s in sides:
        rows.append(episode_metrics(s["info"]["episode_records"], s["key"], seed,
                                    s["reward"], s["terminated"]))
        s["env"].close()
    return rows


def mean(rows, player, column):
    """Mean of one column over the rows of one player; None if no day has a value."""
    values = [r[column] for r in rows if r["player"] == player and r[column] is not None]
    return sum(values) / len(values) if values else None


def main():
    parser = argparse.ArgumentParser(description="RL demo (M26): RL agent vs rule baseline")
    parser.add_argument("--model", help="trained model (.pt); without it a random player stands in")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 110)),
                        help="days to run (default: 100-109, never used in training)")
    args = parser.parse_args()

    if args.model:
        ckpt = torch.load(args.model, map_location="cpu")
        env_name = ckpt["config"]["env"]
        rl_title = f"RL agent ({Path(args.model).stem})"
        out_dir = OUT_DIR / Path(args.model).stem
        make_rl_player = lambda env: ModelPlayer(env, ckpt)
    else:
        env_name = "v3"
        rl_title = "RL agent (random stand-in)"
        out_dir = OUT_DIR / "random"
    out_dir.mkdir(parents=True, exist_ok=True)
    env_class = ENVS[env_name]
    print(f"env {env_name}, RL side: {rl_title}")

    rows = []
    for seed in args.seeds:
        video = out_dir / f"day_{seed}.mp4"
        if args.model:
            rule, rl = run_day(seed, video, env_class, rl_title, make_rl_player)
        else:
            rule, rl = run_day(seed, video, env_class, rl_title,
                               lambda env, seed=seed: RandomPlayer(seed))
        rows += [rule, rl]
        print(f"day {seed}: reward rule {rule['total_reward']}, rl {rl['total_reward']}  -> {video}")
    write_csv(rows, out_dir / "demo_metrics.csv")

    print(f"\nmean over {len(args.seeds)} days")
    print(f"{'':28}{'rule':>10}{'rl':>10}")
    for column, name in SUMMARY:
        cells = [mean(rows, p, column) for p in ("rule", "rl")]
        print(f"{name:28}" + "".join(f"{c:>10.1f}" if c is not None else f"{'-':>10}"
                                     for c in cells))


if __name__ == "__main__":
    main()