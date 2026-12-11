"""RL demo for the Neural Networks course (task M26).

One command runs the same days twice, once with the rule baseline and once with the
RL agent, saves a side-by-side video of each day and prints the mean metrics of both.

Run from the repo root:
    python -m ai.scripts.rl_demo
"""
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ai.baselines.rule_baseline import RuleBaseline
from ai.envs.warehouse_env_v3 import WarehouseEnvV3
from ai.metrics.episode_metrics import episode_metrics


class RandomPlayer:
    """Stand-in for the trained model until B16 is ready: a random allowed action."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs, info):
        allowed = np.flatnonzero(info["action_mask"])
        return int(self.rng.choice(allowed))



def label(frame, text):
    """The frame with a white band on top that names the player of this side."""
    band = Image.new("RGB", (frame.shape[1], 40), "white")
    ImageDraw.Draw(band).text((10, 5), text, fill="black", font=ImageFont.load_default(size=26))
    return np.vstack([np.asarray(band), frame])



def run_day(seed, video_path, fps=10):
    """Run day `seed` with both players side by side; save the video; return 2 metric rows."""
    sides = []
    for key, title, make_player in (
            ("rule", "rule baseline", RuleBaseline),
            ("rl", "RL agent (random stand-in until B16)", lambda env: RandomPlayer(seed))):
        env = WarehouseEnvV3(render_mode="rgb_array_list")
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