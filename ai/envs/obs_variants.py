"""Observation variants of grid env v3, for the M15 experiments (2026-12-12).

The env itself is not changed: each variant is a subclass that only edits the observation.
Why: the Q-value of "robot r -> slot s" is read at the cell of slot s, but robot r's busy
value and position are single cells, often far away. A small CNN must learn to carry that
far-away information to the slot cell, and the checkpoints show it did not (one robot left
idle in the worst evaluations). The variants put the information where the Q-value is read.

- v3_busy:      each robot's busy channel is filled with its busy value everywhere.
- v3_busy_dist: v3_busy + one walking-distance map per robot, from the cell where the robot
                will be free (end of its plan and queue), so every slot cell shows how far
                each robot is.

ENVS maps the config name (`env:` in a training config) to the class, for every script.
"""
import numpy as np
from gymnasium import spaces

from ai.envs.warehouse_env_v2 import WarehouseEnvV2
from ai.envs.warehouse_env_v3 import WarehouseEnvV3


class BusyEverywhereV3(WarehouseEnvV3):
    """Experiment B: robot r's busy value fills the whole busy_r channel."""

    def _observation(self):
        obs = super()._observation()
        for r in range(self.n_robots):
            ch = self.ch[f"busy_{r}"]
            obs[ch] = obs[ch].max()          # the only non-zero cell is the robot's cell
        return obs


class BusyDistanceV3(BusyEverywhereV3):
    """Experiment C: B + distance_r channels (walking distance from where robot r is free)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        lay = self.layout
        self.channel_names = self.channel_names + [f"distance_{r}" for r in range(self.n_robots)]
        self.ch = {name: i for i, name in enumerate(self.channel_names)}
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(len(self.channel_names), lay.height, lay.width),
            dtype=np.float32)
        self.distance_norm = lay.width + lay.height     # longer walks are clipped to 1

    def _observation(self):
        base = super()._observation()
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        obs[:len(base)] = base
        for r in range(self.n_robots):
            obs[self.ch[f"distance_{r}"]] = self._distance_map(self._end_cell(r))
        return obs

    def _end_cell(self, r):
        """Where robot r stands when its plan and queue are done (same as the rule baseline)."""
        robot = self.robots[r]
        pos = robot["pos"]
        if not robot["parking"]:            # a parking walk is dropped once work is queued
            for step in robot["plan"]:
                if step[1] is not None:
                    pos = step[1]
        for task in robot["queue"]:
            _, pos = self._task_steps(task, pos)
        return pos

    def _distance_map(self, start):
        """Walking distance from `start` to every cell / distance_norm, clipped to 1.
        A shelf slot (not walkable) gets the distance of its nearest access cell."""
        dist = self._distances_to([start])
        grid = np.full((self.layout.height, self.layout.width), self.distance_norm, dtype=np.float32)
        for (x, y), d in dist.items():
            grid[y, x] = d
        for (x, y), cells in self.layout.access.items():
            grid[y, x] = min(dist.get(c, self.distance_norm) for c in cells)
        return np.minimum(grid / self.distance_norm, 1.0)


class ArrivalV3(WarehouseEnvV3):
    """Experiment D (B16): busy_r = robot r's arrival time at the box of the pending decision,
    on the whole channel. Arrival = seconds until free + walk from where it will be free,
    the same quantity the rule baseline compares. The net still makes the choice.
    Scale: one longest task = 1.0 (busy uses 8 longest tasks: robot differences were too small)."""

    def _observation(self):
        obs = super()._observation()
        if self.pending is None:
            return obs
        if getattr(self, "_rule", None) is None:
            from ai.baselines.rule_baseline import RuleBaseline
            self._rule = RuleBaseline(self)
            self._arrival_norm = self._longest_task_s()
        box = self.pending["box"]
        k = box["slot"] if box["state"] == "stored" else self.pickup_k
        targets = self._rule._box_cells(k)
        for r in range(self.n_robots):
            obs[self.ch[f"busy_{r}"]] = self._scale(self._rule._arrival_s(r, targets))
        return obs

    def _scale(self, seconds):
        """Arrival seconds -> channel value: one longest task = 1.0, longer is clipped."""
        return min(seconds / self._arrival_norm, 1.0)


class ArrivalTimeV3(ArrivalV3):
    """Experiment E (B16): v3_arrival + one channel with the time of day.
    Q is close to the waiting cost left in the day, which depends on the hour; without it the
    net mixes up early and late states. Value = t / 3 h, clipped to 1 (fixed scale, so it does
    not change if max_episode_s changes; most days end before 3 h)."""

    TIME_SCALE_S = 10800

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        lay = self.layout
        self.channel_names = self.channel_names + ["time_of_day"]
        self.ch = {name: i for i, name in enumerate(self.channel_names)}
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(len(self.channel_names), lay.height, lay.width),
            dtype=np.float32)

    def _observation(self):
        base = super()._observation()
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        obs[:len(base)] = base
        obs[self.ch["time_of_day"]] = min(self.t / self.TIME_SCALE_S, 1.0)
        return obs


class ArrivalLogV3(ArrivalV3):
    """Experiment F (B16, Mohammed's point 3): v3_arrival with a log scale, so long queues
    (crushing days) are not all clipped to 1. value = log(1 + t/30) / log(1 + 1200/30)."""

    def _scale(self, seconds):
        return min(np.log1p(seconds / 30) / np.log1p(1200 / 30), 1.0)


ENVS = {"v2": WarehouseEnvV2, "v3": WarehouseEnvV3,
        "v3_busy": BusyEverywhereV3, "v3_busy_dist": BusyDistanceV3,
        "v3_arrival": ArrivalV3, "v3_arrival_time": ArrivalTimeV3,
        "v3_arrival_log": ArrivalLogV3}