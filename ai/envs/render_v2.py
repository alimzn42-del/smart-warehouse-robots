"""Renderer of grid env v2 and v3 (task M9; v3 support added in B16).

Draws one frame of the env state:
- static layout from the M3 renderer (D21), each shelf cell split into its levels
  (level 0 = lower half, level 1 = upper half);
- boxes on shelf levels, coloured by order (same order = same colour, in every
  env, so an RL panel and a baseline panel use the same colours);
- robots (number + battery bar; a carried box is drawn on the robot);
- counts above the pickup cell (boxes waiting) and the door cell (boxes / capacity);
- a header: clock, orders delivered, customers waiting, total reward.

The renderer only reads the env; it never changes it.
Used by WarehouseEnvV2.render(); not meant to be called directly.

Quick look (random policy, one day), from the repo root:
    python -m ai.envs.render_v2 --seed 0 --gif docs/results/m9_random_day.gif
    python -m ai.envs.render_v2 --seed 0 --human
    python -m ai.envs.render_v2 --env v3 --seed 0 --gif ai/results/v3_random_day.gif
"""
import argparse
import zlib

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

from shared.layout.render_layout import COLORS, draw_layout, legend_handles

# Order colours: 10 clear colours; no red, so a box is never mistaken for keepout.
ORDER_COLORS = ["#aaffc3", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
                "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#008080"]
ROBOT_COLOR = "#212121"
WAITING_COLOR = "#fb8c00"     # robot waiting: another robot works on its cell (congestion)
BATTERY_COLOR = "#43a047"
CELL_PX = 48                  # pixels per cell in the frame


def order_color(order_id):
    """Same order -> same colour, in every process and every env (crc32, not hash())."""
    return ORDER_COLORS[zlib.crc32(str(order_id).encode()) % len(ORDER_COLORS)]


def clock(t):
    h, rest = divmod(int(t), 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}"


class WarehouseRenderer:
    def __init__(self, env, mode):
        self.env = env
        self.mode = mode
        lay = env.layout
        size = (lay.width * CELL_PX / 100 + 4.2, lay.height * CELL_PX / 100 + 1.0)
        if mode == "human":
            import matplotlib.pyplot as plt     # window: needs pyplot and a GUI backend
            plt.ion()
            self.fig = plt.figure(figsize=size)
        else:
            self.fig = Figure(figsize=size, dpi=100)   # off-screen, no window, no pyplot
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_subplot(1, 1, 1)
        draw_layout(self.ax, lay)
        self.ax.tick_params(labelsize=7)

        # Level lines inside shelf cells (static).
        for x, y in lay.cells["shelf_slot"]:
            for lv in range(1, env.levels):
                yy = y - 0.5 + lv / env.levels
                self.ax.plot([x - 0.5, x + 0.5], [yy, yy], color="white", linewidth=0.8)

        handles = legend_handles() + [
            Line2D([], [], marker="o", color="w", markerfacecolor=ROBOT_COLOR,
                   markersize=10, label="robot (number)"),
            Line2D([], [], marker="o", color="w", markerfacecolor=WAITING_COLOR,
                   markersize=10, label="robot waiting (cell busy)"),
            Patch(facecolor="white", edgecolor="black", label="box (colour = order)"),
            Patch(facecolor="none", edgecolor="none", label="shelf: top half = upper floor"),
            Patch(facecolor="none", edgecolor="none", label="          bottom half = ground floor"),
        ]
        self.ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                       fontsize=8)
        self.ax.set_title("time", fontsize=9, loc="left")     # reserve room for the header
        self.fig.tight_layout()
        self.dynamic = []          # artists redrawn every frame

    def draw(self):
        """Draw the current env state. Returns an RGB array (H, W, 3) uint8."""
        for artist in self.dynamic:
            artist.remove()
        self.dynamic = []
        env = self.env
        ax = self.ax
        levels = env.levels
        h = 1.0 / levels

        # Boxes on shelf levels (also slots reserved for a box still at the pickup point:
        # drawn with a dashed edge, so the decision is visible right away).
        for k, box in enumerate(env.slot_box):
            if box is None or box["state"] == "carried":
                continue
            (x, y), level = env._slot_of(k)
            reserved = box["state"] == "queue"
            rect = Rectangle((x - 0.4, y - 0.5 + level * h + 0.05 * h), 0.8, 0.9 * h,
                             facecolor="none" if reserved else order_color(box["order_id"]),
                             edgecolor=order_color(box["order_id"]) if reserved else "black",
                             linestyle="--" if reserved else "-", linewidth=1.0)
            self.dynamic.append(ax.add_patch(rect))

        # Robots: body, number, battery bar, carried box.
        # Robots on the same cell (free movement, or one waiting for a work cell) are drawn
        # smaller and side by side, so none hides another. Only the drawing moves, not the robot.
        sharing = {}
        for r, robot in enumerate(env.robots):
            sharing.setdefault(tuple(robot["pos"]), []).append(r)
        for r, robot in enumerate(env.robots):
            group = sharing[tuple(robot["pos"])]
            n = len(group)
            scale = 1.0 if n == 1 else 0.5
            x, y = robot["pos"]
            x = x + (group.index(r) - (n - 1) / 2) / n
            body = WAITING_COLOR if self._is_waiting(r) else ROBOT_COLOR
            self.dynamic.append(ax.add_patch(Circle((x, y), 0.32 * scale, color=body, zorder=3)))
            carried = self._carried_box(robot)
            if carried is not None:
                self.dynamic.append(ax.add_patch(Rectangle(
                    (x - 0.15 * scale, y - 0.15 * scale), 0.3 * scale, 0.3 * scale,
                    facecolor=order_color(carried["order_id"]),
                    edgecolor="white", linewidth=0.8, zorder=4)))
            self.dynamic.append(ax.text(x, y - 0.02, str(r), color="white", fontsize=8 * scale,
                                        ha="center", va="center", weight="bold", zorder=5))
            battery = self._battery(r)
            self.dynamic.append(ax.add_patch(Rectangle(
                (x - 0.4 * scale, y + 0.36), 0.8 * scale, 0.1, facecolor="white",
                edgecolor="black", linewidth=0.5, zorder=3)))
            self.dynamic.append(ax.add_patch(Rectangle(
                (x - 0.4 * scale, y + 0.36), 0.8 * scale * battery, 0.1,
                facecolor=BATTERY_COLOR, zorder=4)))
        # Counts above the pickup and door cells (on the cell itself a robot would hide them).
        at_door = sum(o["at_door"] for o in env.orders.values() if not o["delivered"])
        capacity = env.layout.delivery_door_capacity
        for (cx, cy), label in ((env.pickup_cell, f"wait\n{len(env.pickup_queue)}"),
                                (env.door_cell, f"door\n{at_door}/{capacity}")):
            self.dynamic.append(ax.text(cx, min(cy + 1, env.layout.height - 1), label,
                                        color="white", fontsize=7, ha="center", va="center",
                                        weight="bold", linespacing=0.9))

        # Header.
        delivered = sum(1 for o in env.orders.values() if o["delivered"])
        ax.set_title(
            f"time {clock(env.t)}   orders delivered {delivered}/{len(env.orders)}   "
            f"customers waiting {env._customers_waiting()}   "
            f"boxes waiting {len(env.pickup_queue)}   at door {at_door}/{capacity}   "
            f"total reward {env.total_reward:.1f}",
            fontsize=9, loc="left")

        self.fig.canvas.draw()
        if self.mode == "human":
            import matplotlib.pyplot as plt
            plt.pause(1.0 / env.metadata["render_fps"])
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()

    def _carried_box(self, robot):
        """The box the robot holds now (picked up, not yet placed), or None."""
        for step in robot["plan"]:
            box = step[3]
            if box is not None and box["state"] == "carried":
                return box
        return None

    def _is_waiting(self, r):
        """True if robot r is blocked: its next step is work on its cell, and another robot
        holds that cell's lock (same test as the env's _robot_tick, read only)."""
        robot = self.env.robots[r]
        if not robot["plan"] or robot["plan"][0][2] is None:
            return False
        holder = self.env.locks.get(robot["pos"])
        return holder is not None and holder != r

    def _battery(self, r):
        """Battery level of robot r in [0, 1]: real battery (env v3, A5) or the v2 placeholder."""
        bat_cfg = self.env.cfg["robots"].get("battery")
        if bat_cfg:
            return self.env.robots[r]["battery"] / bat_cfg["max_capacity"]
        return float(self.env.cfg["robots"]["battery_placeholder"])

    def close(self):
        if self.mode == "human":
            import matplotlib.pyplot as plt
            plt.close(self.fig)


def main():
    """One day with a random policy: save it as a GIF, or show it in a window."""
    from ai.envs.warehouse_env_v2 import WarehouseEnvV2
    from ai.envs.warehouse_env_v3 import WarehouseEnvV3

    parser = argparse.ArgumentParser(description="Look at one grid env day (random policy).")
    parser.add_argument("--env", choices=["v2", "v3"], default="v2", help="grid env version")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gif", help="save the day as a GIF to this path")
    parser.add_argument("--human", action="store_true", help="show the day in a window")
    parser.add_argument("--every", type=int, default=2,
                        help="GIF: keep one frame in this many (smaller file)")
    args = parser.parse_args()
    if not args.gif and not args.human:
        parser.error("give --gif PATH or --human")

    env_class = {"v2": WarehouseEnvV2, "v3": WarehouseEnvV3}[args.env]
    env = env_class(render_mode="human" if args.human else "rgb_array_list")
    rng = np.random.default_rng(args.seed)
    obs, info = env.reset(seed=args.seed)
    frames = []
    while True:
        action = int(rng.choice(np.flatnonzero(info["action_mask"])))
        obs, reward, terminated, truncated, info = env.step(action)
        if args.gif:
            frames += env.render()
        if terminated or truncated:
            break
    if args.gif:
        frames += env.render()
        from PIL import Image
        kept = [Image.fromarray(f) for f in frames[::args.every]]
        kept[0].save(args.gif, save_all=True, append_images=kept[1:], loop=0,
                     duration=int(1000 / env.metadata["render_fps"]))
        print(f"{len(kept)} frames -> {args.gif}  (day ended at {clock(env.t)})")
    env.close()


if __name__ == "__main__":
    main()