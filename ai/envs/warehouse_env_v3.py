"""Grid env v3 of the smart warehouse (task A5).

Several robots (3 by default) store boxes on shelf slots and bring boxes to the
delivery door. The policy decides robot assignment and storage slot (D3):
- storage decision: which robot carries the box and which slot level it goes to;
- door decision (retrieval or direct delivery, D17): which robot carries the box.
  Only when retrieval_policy is "rl"; with "rule" the first idle robot takes it.
Everything else is a fixed rule, the same for RL and baseline: routing (D17),
shortest paths, door reservation, parking, and locks on work places.

Actions. Each robot owns a block of `per_robot` actions:
    robot = a // per_robot,  k = a % per_robot
    k <  n_slot_levels -> slot level k (slot k // levels, level k % levels)
    k == n_slot_levels -> the pickup point (direct-delivery boxes only)
The valid actions of each decision are in info["action_mask"].
`action_cells` maps every action to (q_channel, y, x) of a fully convolutional
Q-map with n_robots * levels channels (D5).

Inputs:
- layout: shared/layout_spec.yaml, read through the shared loader
- orders: A4 order generator, format of shared/data_contract.md
- numbers: ai/configs/env_v3.yaml

Rendering (task M9, ported from env v2): render_mode "human", "rgb_array" or "rgb_array_list";
the drawing code is in ai/envs/render_v2.py and only reads the env state.

Run from the repo root (imports use the repo root as the package root).
"""
import math
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from shared.layout.loader import NEIGHBOURS, WALKABLE_TYPES, load_layout
from shared.order_generator import generate, validate
from shared.order_generator.generator import DEFAULT_SETTINGS

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "ai" / "configs" / "env_v3.yaml"
SUPPORTED_CONFIG_VERSIONS = {"2.0"}
RETRIEVAL_POLICIES = {"rl", "rule"}
# A generated day with no decision is skipped; draw another one, at most this often.
MAX_SCENARIO_DRAWS = 10


def _is_int(v):
    """True for int, not bool (YAML true/false are never numbers)."""
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    """True for a finite int or float, not bool."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load_config(path=DEFAULT_CONFIG_PATH):
    """Read the env config and check that every value is present and valid."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("config_version") not in SUPPORTED_CONFIG_VERSIONS:
        raise ValueError(f"unsupported config_version: {cfg.get('config_version')!r}")

    robots = cfg["robots"]
    if not _is_int(robots["count"]) or robots["count"] < 1:
        raise ValueError(f"robots.count must be an int >= 1, got {robots['count']!r}")
    if "battery" in robots:
        bat = robots["battery"]
        if not isinstance(bat, dict):
            raise ValueError("robots.battery must be a mapping")
        for key in ("max_capacity", "drain_per_cell", "charge_per_second", "low_threshold", "charge_until"):
            if not _is_num(bat.get(key)):
                raise ValueError(f"robots.battery.{key} must be a number")
        if bat["drain_per_cell"] < 0:
            raise ValueError("robots.battery.drain_per_cell must be >= 0")
        if bat["charge_per_second"] <= 0:
            raise ValueError("robots.battery.charge_per_second must be > 0")
        if not (0 <= bat["low_threshold"] < bat["charge_until"] <= bat["max_capacity"]):
            raise ValueError("robots.battery must satisfy 0 <= low_threshold < charge_until <= max_capacity")
        if bat["max_capacity"] <= 0:
            raise ValueError("robots.battery.max_capacity must be > 0")
        # Optional charging rules (2026-12-12); absent = the original rule.
        if "idle_charge_below" in bat and not (
                _is_num(bat["idle_charge_below"])
                and 0 <= bat["idle_charge_below"] <= bat["charge_until"]):
            raise ValueError("robots.battery.idle_charge_below must be a number in [0, charge_until]")
        if "leave_charger_at" in bat and not (
                _is_num(bat["leave_charger_at"])
                and bat["low_threshold"] <= bat["leave_charger_at"] <= bat["charge_until"]):
            raise ValueError("robots.battery.leave_charger_at must be a number in "
                             "[low_threshold, charge_until]")
    else:
        battery = robots.get("battery_placeholder", 1.0)
        if not _is_num(battery) or not 0.0 <= battery <= 1.0:
            raise ValueError(f"robots.battery_placeholder must be in [0, 1], got {battery!r}")
    scale = cfg["observation"]["busy_scale_tasks"]
    if not _is_int(scale) or scale < 1:
        raise ValueError(f"observation.busy_scale_tasks must be an int >= 1, got {scale!r}")
    if cfg.get("retrieval_policy") not in RETRIEVAL_POLICIES:
        raise ValueError(f"retrieval_policy must be one of {sorted(RETRIEVAL_POLICIES)}, "
                         f"got {cfg.get('retrieval_policy')!r}")

    t = cfg["time"]
    for key in ("move_cell_s", "load_pickup_s", "unload_door_s", "max_episode_s"):
        if not _is_int(t[key]) or t[key] < 1:
            raise ValueError(f"time.{key} must be an int >= 1, got {t[key]!r}")
    handling = t["shelf_handling_s"]
    if (not isinstance(handling, list) or not handling
            or not all(_is_int(v) and v >= 1 for v in handling)):
        raise ValueError(f"time.shelf_handling_s must be a list of ints >= 1, got {handling!r}")

    for key in ("frame_every_s", "fps"):
        v = cfg["render"][key]
        if not _is_int(v) or v < 1:
            raise ValueError(f"render.{key} must be an int >= 1, got {v!r}")

    for key in ("customer_wait_per_min", "box_wait_per_min"):
        w = cfg["reward"][key]
        if not _is_num(w) or w < 0:
            raise ValueError(f"reward.{key} must be a finite number >= 0, got {w!r}")
    if not isinstance(cfg.get("generator_settings"), dict):
        raise ValueError("generator_settings must be a mapping (may be empty)")
    return cfg


class WarehouseEnvV3(gym.Env):
    """Gymnasium env: several robots, store + retrieve, RL picks robot and slot."""

    # human: window updated during step(); rgb_array: render() returns the current frame;
    # rgb_array_list: render() returns every frame since the last reset()/render().
    metadata = {"render_modes": ["human", "rgb_array", "rgb_array_list"], "render_fps": None}

    def __init__(self, config_path=DEFAULT_CONFIG_PATH, layout_path=None, render_mode=None):
        super().__init__()
        self.cfg = load_config(config_path)
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']} "
                             f"or None, got {render_mode!r}")
        self.render_mode = render_mode
        self.metadata = {**self.metadata, "render_fps": self.cfg["render"]["fps"]}
        self.frame_every_s = self.cfg["render"]["frame_every_s"]
        self._renderer = None              # created on the first frame (render_v2.py)
        self._frames = []
        self.layout = load_layout(layout_path) if layout_path else load_layout()
        lay = self.layout

        self.levels = lay.shelf_levels
        if len(self.cfg["time"]["shelf_handling_s"]) != self.levels:
            raise ValueError(
                f"time.shelf_handling_s has {len(self.cfg['time']['shelf_handling_s'])} "
                f"values, the layout has {self.levels} shelf levels"
            )
        for name in ("pickup", "delivery_door", "parking"):
            if not lay.cells.get(name):
                raise ValueError(f"layout has no {name} cell")

        self.n_robots = self.cfg["robots"]["count"]
        if self.n_robots > len(lay.cells["parking"]):
            raise ValueError(f"robots.count is {self.n_robots}, the layout has only "
                             f"{len(lay.cells['parking'])} parking cells (one start cell per robot)")
        self.rule_retrieval = self.cfg["retrieval_policy"] == "rule"
        self.slots = sorted(lay.cells["shelf_slot"])
        self.n_slot_levels = len(self.slots) * self.levels
        self.pickup_k = self.n_slot_levels                 # last action of each robot block
        self.per_robot = self.n_slot_levels + 1
        self.n_actions = self.n_robots * self.per_robot
        self.pickup_cell = lay.cells["pickup"][0]
        self.door_cell = lay.cells["delivery_door"][0]
        self.parking_cells = sorted(lay.cells["parking"])
        self.charger_cells = sorted(lay.cells.get("charger", []))
        if "battery" in self.cfg["robots"] and not self.charger_cells:
            raise ValueError("robots.battery is configured but layout has no charger cells")

        # Scales of the number channels, so they stay between 0 and 1.
        # Taken from the generator settings and the layout, never typed by hand.
        gen = {**DEFAULT_SETTINGS, **self.cfg["generator_settings"]}
        self.time_norm_s, self.coming_norm = self._scales(gen, gen["box_capacity"])
        self.boxes_waiting_norm = self.n_slot_levels
        self.customers_waiting_norm = lay.delivery_door_capacity
        self._path_cache = {}
        # Busy scale: several tasks, so a robot with a long queue still differs from one task.
        self.busy_norm_s = self._longest_task_s() * self.cfg["observation"]["busy_scale_tasks"]

        # Channels: 4 static, 3 per robot, one per level, same order, 4 numbers, decision type.
        per_robot_channels = []
        for r in range(self.n_robots):
            per_robot_channels += [f"robot_{r}", f"battery_{r}", f"busy_{r}"]
        self.channel_names = (
            ["blocked", "shelf", "pickup", "door"]
            + per_robot_channels
            + [f"level_{lv}_full" for lv in range(self.levels)]
            + ["same_order", "time_to_customer", "boxes_coming",
               "boxes_waiting", "customers_waiting", "door_decision"]
        )
        self.ch = {name: i for i, name in enumerate(self.channel_names)}
        self.static_layers = self._build_static_layers()

        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(len(self.channel_names), lay.height, lay.width),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self.n_actions)
        self.n_q_channels = self.n_robots * self.levels
        self.action_cells = self._build_action_cells()
        self._done = True

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        """Start a new day. options={"scenario": dict} replays a fixed scenario."""
        super().reset(seed=seed)
        self._done = True       # stays True if this reset fails, so step() refuses to run
        if options and "scenario" in options:
            scenario = options["scenario"]
            problems = validate(scenario)
            if problems:
                raise ValueError("invalid scenario:\n - " + "\n - ".join(problems[:10]))
            self._check_scales(scenario)
            if not self._start_day(scenario):
                raise ValueError("scenario has no decision to make")
        else:
            for _ in range(MAX_SCENARIO_DRAWS):
                scenario_seed = int(self.np_random.integers(0, 2**31 - 1))
                if self._start_day(generate(scenario_seed, self.cfg["generator_settings"])):
                    break
            else:
                raise ValueError(f"{MAX_SCENARIO_DRAWS} generated scenarios in a row had no "
                                 "decision: check generator_settings")
        return self._observation(), self._info()

    def step(self, action):
        """Apply the decision `action`, then run the clock to the next decision."""
        if self._done:
            raise RuntimeError("episode is over: call reset() first")
        action = int(action)
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action {action} is outside 0..{self.n_actions - 1}")
        if not self.action_mask()[action]:
            raise ValueError(f"action {action} is not allowed for this {self.pending['kind']} decision")

        robot, k = divmod(action, self.per_robot)
        box = self.pending["box"]
        if self.pending["kind"] == "store":
            box["slot"] = k
            self.slot_box[k] = box
            self.robots[robot]["queue"].append(("store", box))
        else:
            self._commit_door(box, robot)
            self.robots[robot]["queue"].append(("door", box))
        self.pending = None

        status, reward = self._run_until_decision()
        terminated = status == "terminated"
        truncated = status == "truncated"
        self._done = terminated or truncated
        info = self._info()
        if self._done:
            info["episode_records"] = self.episode_records()
        return self._observation(), reward, terminated, truncated, info

    def action_mask(self):
        """1 = allowed for the pending decision, 0 = impossible."""
        mask = np.zeros(self.n_actions, dtype=np.int8)
        if self.pending is None:
            return mask
        box = self.pending["box"]
        if self.pending["kind"] == "store":
            free = np.array([b is None for b in self.slot_box], dtype=np.int8)
            for r in range(self.n_robots):
                start = r * self.per_robot
                mask[start:start + self.n_slot_levels] = free
        else:
            k = box["slot"] if box["state"] == "stored" else self.pickup_k
            for r in range(self.n_robots):
                mask[r * self.per_robot + k] = 1
        return mask

    def render(self):
        """Gymnasium render. Drawing only reads the env state; it never changes it."""
        if self.render_mode == "rgb_array":
            return self._get_renderer().draw()
        if self.render_mode == "rgb_array_list":
            frames, self._frames = self._frames, []
            return frames
        return None            # "human" draws during step(); None draws nothing

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _get_renderer(self):
        if self._renderer is None:
            from ai.envs.render_v2 import WarehouseRenderer    # matplotlib only when rendering
            self._renderer = WarehouseRenderer(self, self.render_mode)
        return self._renderer

    def _capture_frame(self):
        """Called every frame_every_s simulated seconds (and at the start of the day)."""
        if self.render_mode == "human":
            self._get_renderer().draw()
        elif self.render_mode == "rgb_array_list":
            self._frames.append(self._get_renderer().draw())

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _scales(settings, box_capacity):
        """Time scale and boxes-coming scale of the observation, from generator settings."""
        time_norm_s = settings["late_wait_s"][1] + settings["pickup_error_s"]
        coming_norm = max(1, -(-settings["max_containers"] // box_capacity) - 1)
        return time_norm_s, coming_norm

    def _check_scales(self, scenario):
        """A replayed scenario must give the same observation scales as the training config."""
        settings = {**DEFAULT_SETTINGS,
                    **{k: v for k, v in scenario["generator"]["settings"].items()
                       if k in DEFAULT_SETTINGS}}
        scales = self._scales(settings, scenario["box_capacity"])
        if scales != (self.time_norm_s, self.coming_norm):
            raise ValueError(
                f"scenario generator settings give observation scales {scales}, the env config "
                f"gives {(self.time_norm_s, self.coming_norm)}: use the same generator settings "
                "(late_wait_s, pickup_error_s, max_containers, box_capacity)")

    def _distances_to(self, targets):
        """BFS from the target cells: walking distance (in cells) of every reachable cell."""
        dist = {cell: 0 for cell in targets}
        queue = deque(targets)
        while queue:
            x, y = queue.popleft()
            for dx, dy in NEIGHBOURS:
                nxt = (x + dx, y + dy)
                if (0 <= nxt[0] < self.layout.width and 0 <= nxt[1] < self.layout.height
                        and nxt not in dist
                        and self.layout.type_at(*nxt) in WALKABLE_TYPES):
                    dist[nxt] = dist[(x, y)] + 1
                    queue.append(nxt)
        return dist

    def _longest_task_s(self):
        """Longest possible single task, from the farthest cell: unit of the busy scale."""
        t = self.cfg["time"]
        move = t["move_cell_s"]
        hmax = max(t["shelf_handling_s"])
        to_pickup = self._distances_to([self.pickup_cell])
        to_door = self._distances_to([self.door_cell])
        far_pickup = max(to_pickup.values())
        longest = (far_pickup + to_pickup[self.door_cell]) * move \
            + t["load_pickup_s"] + t["unload_door_s"]                        # direct delivery
        for slot in self.slots:
            access = self.layout.access[slot]
            to_access = self._distances_to(access)
            store = (far_pickup + to_access[self.pickup_cell]) * move \
                + t["load_pickup_s"] + hmax
            retrieve = (max(to_access.values()) + min(to_door[a] for a in access)) * move \
                + hmax + t["unload_door_s"]
            longest = max(longest, store, retrieve)
        return longest

    def _build_static_layers(self):
        lay = self.layout
        layers = np.zeros((4, lay.height, lay.width), dtype=np.float32)
        for x, y in lay.cells.get("wall", []) + lay.cells.get("keepout", []):
            layers[0, y, x] = 1.0
        for x, y in lay.cells["shelf_slot"]:
            layers[1, y, x] = 1.0
        layers[2, self.pickup_cell[1], self.pickup_cell[0]] = 1.0
        layers[3, self.door_cell[1], self.door_cell[0]] = 1.0
        return layers

    def _build_action_cells(self):
        """Action -> (q_channel, y, x): where its Q-value sits in the network's Q-map."""
        cells = np.zeros((self.n_actions, 3), dtype=np.int64)
        for a in range(self.n_actions):
            robot, k = divmod(a, self.per_robot)
            if k == self.pickup_k:
                (x, y), level = self.pickup_cell, 0
            else:
                (x, y), level = self._slot_of(k)
            cells[a] = (robot * self.levels + level, y, x)
        return cells

    # ------------------------------------------------------------------
    # Day and clock
    # ------------------------------------------------------------------
    def _start_day(self, scenario):
        """Load the scenario and run to the first decision. False if there is none."""
        self.scenario = scenario
        self.box_capacity = scenario["box_capacity"]
        self.events = scenario["events"]
        self.next_event = 0
        self.t = 0
        self.orders = {}
        self.pickup_queue = []
        self.slot_box = [None] * self.n_slot_levels
        self.pending = None
        self.locks = {}            # work cell -> robot holding it
        self.park_owner = {}       # parking cell -> robot that reserved it
        self.charger_owner = {}    # charger cell -> robot that reserved it
        self.all_boxes = []        # every box of the day, for the metrics (B13)
        self.backlog_sum = 0       # boxes waiting at pickup, summed over seconds (B13)
        self.backlog_max = 0
        self.seconds_run = 0       # seconds simulated, for the backlog mean (B13)
        self.robots = []
        for r in range(self.n_robots):              # one parking cell each (checked in __init__)
            cell = self.parking_cells[r]
            self.park_owner[cell] = r
            bat_cfg = self.cfg["robots"].get("battery")
            battery = bat_cfg["max_capacity"] if bat_cfg else 0.0
            self.robots.append({"pos": cell, "plan": deque(), "queue": deque(),
                                "parking": False, "park_cell": cell, "wait_s": 0,
                                "distance": 0, "battery": battery})
        self.total_reward = 0.0    # sum of the waiting cost since the day started (shown by render)
        self._frames = []
        self._capture_frame()

        status, _ = self._run_until_decision()
        self._done = status != "decision"
        return not self._done

    def _run_until_decision(self):
        """Move the clock one second at a time. Return (status, reward)."""
        reward = 0.0
        while True:
            self._reveal_events()
            self._hand_over()
            self.pending = self._find_decision()
            if self.pending is not None:
                return "decision", reward
            if self._all_delivered():
                return "terminated", reward
            if self.t >= self.cfg["time"]["max_episode_s"]:
                return "truncated", reward

            cost = self._waiting_cost_per_second()
            reward -= cost
            self.total_reward -= cost
            backlog = len(self.pickup_queue)
            self.backlog_sum += backlog
            self.backlog_max = max(self.backlog_max, backlog)
            self.seconds_run += 1
            for r in range(self.n_robots):
                self._robot_tick(r)
            self.t += 1
            if self.t % self.frame_every_s == 0:
                self._capture_frame()

    def _find_decision(self):
        """Door boxes first (customers cost more), then storage."""
        if not self.rule_retrieval:
            box = self._find_door_box()
            if box is not None:
                return {"kind": "door", "box": box}
        box = self._find_pending_box()
        if box is not None:
            return {"kind": "store", "box": box}
        return None

    def _reveal_events(self):
        """Process every event with time_s <= now, in list order (contract 3.1)."""
        while self.next_event < len(self.events) and self.events[self.next_event]["time_s"] <= self.t:
            event = self.events[self.next_event]
            self.next_event += 1
            data = event["data"]
            kind = event["type"]
            if kind == "order_placed":
                total_boxes = -(-data["containers_requested"] // self.box_capacity)
                if total_boxes > self.layout.delivery_door_capacity:
                    raise ValueError(
                        f"order {data['order_id']} has {total_boxes} boxes, more than the "
                        f"door capacity {self.layout.delivery_door_capacity}: it could never be handed over"
                    )
                self.orders[data["order_id"]] = {
                    "customer_id": data["customer_id"],
                    "pickup_time_s": data["pickup_time_s"],
                    "total_boxes": total_boxes,
                    "arrived_boxes": 0,
                    "completed": False,
                    "customer_time": None,
                    "customer_seq": None,
                    "door_reserved": False,
                    "at_door": 0,
                    "delivered": False,
                    "delivered_s": None,
                }
            elif kind == "box_arrived":
                order = self.orders[data["order_id"]]
                order["arrived_boxes"] += 1
                # D17: the route is chosen once, here, from the event order.
                route = "door" if order["customer_time"] is not None else "shelf"
                box = {
                    "order_id": data["order_id"],
                    "box_index": data["box_index"],
                    "route": route,
                    "slot": None,
                    "state": "queue",
                    "door_robot": None,
                    "arrived_s": event["time_s"],
                    "stored_s": None,
                }
                self.pickup_queue.append(box)
                self.all_boxes.append(box)
            elif kind == "order_completed":
                self.orders[data["order_id"]]["completed"] = True
            elif kind == "customer_arrived":
                self.orders[data["order_id"]]["customer_time"] = event["time_s"]
                self.orders[data["order_id"]]["customer_seq"] = self.next_event

    def _hand_over(self):
        """Contract 8.2: customer here, order completed, all boxes at the door."""
        for order in self.orders.values():
            if (not order["delivered"] and order["customer_time"] is not None
                    and order["completed"] and order["at_door"] == order["total_boxes"]):
                order["delivered"] = True
                order["delivered_s"] = self.t

    def _find_pending_box(self):
        """Next shelf box without a slot, if at least one slot level is free.

        Boxes of orders that hold door room come first (see _can_reserve_door),
        otherwise the oldest box first. Same rule as v1.
        """
        if all(box is not None for box in self.slot_box):
            return None
        unslotted = [box for box in self.pickup_queue
                     if box["route"] == "shelf" and box["slot"] is None]
        for box in unslotted:
            if self.orders[box["order_id"]]["door_reserved"]:
                return box
        return unslotted[0] if unslotted else None

    def _find_door_box(self):
        """Next box to bring to the door, or None. Read-only: _commit_door takes it.

        Waiting customers first come first served; an order starts only if all its
        boxes fit at the door and it cannot deadlock (same rules as v1).
        """
        door_used = sum(o["total_boxes"] for o in self.orders.values()
                        if o["door_reserved"] and not o["delivered"])
        capacity = self.layout.delivery_door_capacity
        waiting = sorted(
            (o["customer_seq"], oid) for oid, o in self.orders.items()
            if o["customer_time"] is not None and not o["delivered"]
        )
        for _, oid in waiting:
            order = self.orders[oid]
            if not order["door_reserved"]:
                if door_used + order["total_boxes"] > capacity or not self._can_reserve_door(oid):
                    continue
            box = self._next_box_for_door(oid)
            if box is not None:
                return box
        return None

    def _commit_door(self, box, robot):
        """The door box now belongs to `robot`; its order holds door room."""
        self.orders[box["order_id"]]["door_reserved"] = True
        box["door_robot"] = robot

    def _can_reserve_door(self, order_id):
        """True if the order can reach the door without waiting for a slot nobody frees (v1)."""
        waits_for_slot = any(box["order_id"] == order_id and box["route"] == "shelf"
                             and box["slot"] is None for box in self.pickup_queue)
        on_a_slot = any(box is not None and box["order_id"] == order_id
                        for box in self.slot_box)
        return not waits_for_slot or on_a_slot

    def _next_box_for_door(self, order_id):
        """A stored box of the order, else a direct box at the pickup point; not yet taken by a robot."""
        for box in self.slot_box:
            if (box is not None and box["order_id"] == order_id and box["state"] == "stored"
                    and box["door_robot"] is None):
                return box
        for box in self.pickup_queue:
            if box["order_id"] == order_id and box["route"] == "door" and box["door_robot"] is None:
                return box
        return None

    def _all_delivered(self):
        return (self.next_event == len(self.events)
                and all(order["delivered"] for order in self.orders.values()))

    def _customers_waiting(self):
        """People at the door: one customer waiting for two orders counts once (contract 6.4)."""
        return len({o["customer_id"] for o in self.orders.values()
                    if o["customer_time"] is not None and not o["delivered"]})

    def _waiting_cost_per_second(self):
        w = self.cfg["reward"]
        customers = self._customers_waiting()
        boxes = len(self.pickup_queue)
        return (w["customer_wait_per_min"] * customers + w["box_wait_per_min"] * boxes) / 60.0

    # ------------------------------------------------------------------
    # Robots
    # ------------------------------------------------------------------
    # A plan is the list of steps of the robot's current task.
    # Each step is [seconds_left, cell, event, box]:
    # when seconds_left reaches 0, the robot stands on `cell` (if not None)
    # and `event` (if not None) happens to `box`.
    # A step with an event is work: it needs the lock of the cell the robot stands on.
    def _robot_tick(self, r):
        """Advance robot r by one second."""
        robot = self.robots[r]
        if robot["parking"] and self._has_work(r):
            robot["plan"].clear()            # parking is not a task: drop it
            robot["parking"] = False
        if not robot["plan"]:
            self._start_next_task(r)
        if not robot["plan"]:
            return
        step = robot["plan"][0]
        if step[2] is not None:
            holder = self.locks.get(robot["pos"])
            if holder is None:
                self.locks[robot["pos"]] = r
            elif holder != r:
                robot["wait_s"] += 1         # another robot works here: wait this second
                return
        step[0] -= 1
        if step[0] == 0:
            robot["plan"].popleft()
            _, cell, event, box = step
            if cell is not None:
                robot["pos"] = cell
                robot["distance"] += 1
                if "battery" in self.cfg["robots"]:
                    robot["battery"] = max(0.0, robot["battery"] - self.cfg["robots"]["battery"]["drain_per_cell"])
            if event is not None:
                if event == "charge":
                    robot["battery"] = min(
                        self.cfg["robots"]["battery"]["max_capacity"],
                        robot["battery"] + self.cfg["robots"]["battery"]["charge_per_second"]
                    )
                    del self.locks[robot["pos"]]
                else:
                    del self.locks[robot["pos"]]
                    self._apply_event(event, box)
            if robot["parking"] and not robot["plan"]:
                robot["parking"] = False     # arrived; the parking cell stays reserved

    def _has_work(self, r):
        if self.robots[r]["queue"]:
            return True
        return self.rule_retrieval and self._find_door_box() is not None

    def _start_next_task(self, r):
        """Plan robot r's next task; park when there is none."""
        robot = self.robots[r]
        
        bat_cfg = self.cfg["robots"].get("battery")
        if bat_cfg:
            if robot["pos"] in self.charger_cells and robot["battery"] < bat_cfg["charge_until"]:
                # R2 (interruptible charging): work waits and the battery is high enough -> leave.
                leave_at = bat_cfg.get("leave_charger_at")
                if (leave_at is not None and robot["queue"] and not self.rule_retrieval
                        and robot["battery"] >= leave_at):
                    if self.charger_owner.get(robot["pos"]) == r:
                        del self.charger_owner[robot["pos"]]
                    task = robot["queue"].popleft()
                    self._release_parking(r)
                    steps, _ = self._task_steps(task, robot["pos"])
                    robot["plan"].extend(steps)
                    return
                owner = self.charger_owner.get(robot["pos"])
                if owner is None or owner == r:
                    self.charger_owner[robot["pos"]] = r
                    robot["plan"].append([1, None, "charge", None])
                else:
                    robot["wait_s"] += 1
                return
            if robot["pos"] in self.charger_cells and robot["battery"] >= bat_cfg["charge_until"]:
                if self.charger_owner.get(robot["pos"]) == r:
                    del self.charger_owner[robot["pos"]]
            if robot["battery"] < bat_cfg["low_threshold"]:
                self._go_charge(r)
                return
            # R1 (opportunistic charging): no work, battery below the idle limit,
            # a charger is free -> charge instead of parking.
            idle_below = bat_cfg.get("idle_charge_below")
            if (idle_below is not None and not self._has_work(r)
                    and robot["battery"] < idle_below
                    and any(c not in self.charger_owner for c in self.charger_cells)):
                self._go_charge(r)
                return

        task = None
        if self.rule_retrieval:
            box = self._find_door_box()
            if box is not None:
                self._commit_door(box, r)
                task = ("door", box)
        if task is None and robot["queue"]:
            task = robot["queue"].popleft()
        if task is None:
            self._go_park(r)
            return
        self._release_parking(r)
        steps, _ = self._task_steps(task, robot["pos"])
        robot["plan"].extend(steps)

    def _go_charge(self, r):
        """A5: Go to the nearest free charger and start charging."""
        robot = self.robots[r]
        self._release_parking(r) # Blocker 1 Fix: Release parking before leaving

        if robot["pos"] in self.charger_cells:
            self.charger_owner[robot["pos"]] = r
            robot["plan"].append([1, None, "charge", None])
            return

        free = [c for c in self.charger_cells if c not in self.charger_owner]
        targets = free if free else self.charger_cells
        
        path = self._shortest_path(robot["pos"], targets)
        if not path:
            return
        target = path[-1]
        self.charger_owner.setdefault(target, r) # Reserve only if free, otherwise wait
        
        for cell in path:
            robot["plan"].append([self.cfg["time"]["move_cell_s"], cell, None, None])
        robot["plan"].append([1, None, "charge", None])

    def _go_park(self, r):
        """Idle robot: go to the nearest free parking cell, reserved in robot order."""
        robot = self.robots[r]
        if robot["park_cell"] is not None:
            return
        free = [c for c in self.parking_cells if c not in self.park_owner]
        if not free:
            return                           # no free parking cell: stay here
        path = self._shortest_path(robot["pos"], free)
        target = path[-1] if path else robot["pos"]
        self.park_owner[target] = r
        robot["park_cell"] = target
        for cell in path:
            robot["plan"].append([self.cfg["time"]["move_cell_s"], cell, None, None])
        robot["parking"] = bool(path)

    def _release_parking(self, r):
        robot = self.robots[r]
        if robot["park_cell"] is not None:
            del self.park_owner[robot["park_cell"]]
            robot["park_cell"] = None

    def _apply_event(self, event, box):
        """Change the warehouse state at the end of a work step."""
        if event == "pick_up":            # box leaves the pickup point
            self.pickup_queue.remove(box)
            box["state"] = "carried"
        elif event == "store":            # box placed on its slot level
            box["state"] = "stored"
            box["stored_s"] = self.t + 1  # the work ends at the end of this second
        elif event == "take":             # box taken from its slot level, slot is free
            self.slot_box[box["slot"]] = None
            box["state"] = "carried"
        elif event == "drop_at_door":     # box left at the delivery door
            box["state"] = "at_door"
            self.orders[box["order_id"]]["at_door"] += 1
        else:
            raise ValueError(f"unknown robot event: {event}")

    def _task_steps(self, task, start):
        """Steps of a task from `start`, and where it ends. Used to plan and to estimate."""
        kind, box = task
        t = self.cfg["time"]
        steps = []
        pos = start

        def go(targets):
            nonlocal pos
            for cell in self._shortest_path(pos, targets):
                steps.append([t["move_cell_s"], cell, None, None])
                pos = cell

        if kind == "store":                                   # pickup -> load -> slot -> place
            slot, level = self._slot_of(box["slot"])
            go([self.pickup_cell])
            steps.append([t["load_pickup_s"], None, "pick_up", box])
            go(self.layout.access[slot])
            steps.append([t["shelf_handling_s"][level], None, "store", box])
        elif box["state"] == "stored":                        # slot -> take -> door -> unload
            slot, level = self._slot_of(box["slot"])
            go(self.layout.access[slot])
            steps.append([t["shelf_handling_s"][level], None, "take", box])
            go([self.door_cell])
            steps.append([t["unload_door_s"], None, "drop_at_door", box])
        else:                                                 # direct (D17): pickup -> door
            go([self.pickup_cell])
            steps.append([t["load_pickup_s"], None, "pick_up", box])
            go([self.door_cell])
            steps.append([t["unload_door_s"], None, "drop_at_door", box])
        return steps, pos

    def _remaining_s(self, r):
        """Estimated seconds until robot r is free: current plan + queued tasks (waits unknown)."""
        robot = self.robots[r]
        total, pos = 0, robot["pos"]
        if not robot["parking"]:          # a parking walk is dropped once work is queued
            total = sum(step[0] for step in robot["plan"])
            for step in robot["plan"]:
                if step[1] is not None:
                    pos = step[1]
        for task in robot["queue"]:
            steps, pos = self._task_steps(task, pos)
            total += sum(step[0] for step in steps)
            
        bat_cfg = self.cfg["robots"].get("battery")
        # With R2 a robot at or above leave_charger_at does not finish its charge.
        leave_at = bat_cfg.get("leave_charger_at") if bat_cfg else None
        if bat_cfg and not (leave_at is not None and robot["battery"] >= leave_at):
            has_charge = any(step[2] == "charge" for step in robot["plan"])
            if has_charge or (robot["pos"] in self.charger_cells and robot["battery"] < bat_cfg["charge_until"]):
                walk_cells = sum(1 for step in robot["plan"] if step[1] is not None)
                expected_bat = max(0.0, robot["battery"] - walk_cells * bat_cfg["drain_per_cell"])
                if expected_bat < bat_cfg["charge_until"]:
                    charge_s = math.ceil((bat_cfg["charge_until"] - expected_bat) / bat_cfg["charge_per_second"])
                    if has_charge:
                        charge_s = max(0, charge_s - 1)
                    total += charge_s
        return total

    def _shortest_path(self, start, targets):
        """BFS over walkable cells. Returns the cells after start, ending on a target."""
        key = (start, tuple(sorted(targets)))
        if key in self._path_cache:
            return self._path_cache[key]
        goal = set(targets)
        previous = {start: None}
        queue = deque([start])
        end = None
        while queue:
            cell = queue.popleft()
            if cell in goal:
                end = cell
                break
            x, y = cell
            for dx, dy in NEIGHBOURS:
                nxt = (x + dx, y + dy)
                if (0 <= nxt[0] < self.layout.width and 0 <= nxt[1] < self.layout.height
                        and nxt not in previous
                        and self.layout.type_at(*nxt) in WALKABLE_TYPES):
                    previous[nxt] = cell
                    queue.append(nxt)
        if end is None:
            raise RuntimeError(f"no path from {start} to {targets}")
        path = []
        while end != start:
            path.append(end)
            end = previous[end]
        path.reverse()
        self._path_cache[key] = path
        return path

    # ------------------------------------------------------------------
    # Observation and info
    # ------------------------------------------------------------------
    def _slot_of(self, k):
        return self.slots[k // self.levels], k % self.levels

    def _observation(self):
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        obs[:4] = self.static_layers
        for r, robot in enumerate(self.robots):
            x, y = robot["pos"]
            obs[self.ch[f"robot_{r}"], y, x] = 1.0
            bat_cfg = self.cfg["robots"].get("battery")
            if bat_cfg:
                battery_val = robot["battery"] / bat_cfg["max_capacity"]
            else:
                battery_val = self.cfg["robots"].get("battery_placeholder", 1.0)
            obs[self.ch[f"battery_{r}"], y, x] = battery_val
            obs[self.ch[f"busy_{r}"], y, x] = min(self._remaining_s(r) / self.busy_norm_s, 1.0)
        for k, box in enumerate(self.slot_box):
            if box is None:
                continue
            (sx, sy), level = self._slot_of(k)
            obs[self.ch[f"level_{level}_full"], sy, sx] = 1.0

        info = self._info()
        obs[self.ch["boxes_waiting"]] = min(info["boxes_waiting"] / self.boxes_waiting_norm, 1.0)
        obs[self.ch["customers_waiting"]] = min(
            info["customers_waiting"] / self.customers_waiting_norm, 1.0)

        if self.pending is not None:
            box = self.pending["box"]
            order = self.orders[box["order_id"]]
            for k, other in enumerate(self.slot_box):
                if other is not None and other["order_id"] == box["order_id"]:
                    (sx, sy), _ = self._slot_of(k)
                    obs[self.ch["same_order"], sy, sx] = 1.0
            # A customer already at the door (contract 3.2: revealed) counts as 0 time left.
            if order["customer_time"] is not None:
                time_left = 0.0
            else:
                time_left = (order["pickup_time_s"] - self.t) / self.time_norm_s
            coming = (order["total_boxes"] - order["arrived_boxes"]) / self.coming_norm
            obs[self.ch["time_to_customer"]] = np.clip(time_left, 0.0, 1.0)
            obs[self.ch["boxes_coming"]] = np.clip(coming, 0.0, 1.0)
            if self.pending["kind"] == "door":
                obs[self.ch["door_decision"]] = 1.0
        return obs

    def _info(self):
        info = {
            "action_mask": self.action_mask(),
            "decision": self.pending["kind"] if self.pending else None,
            "time_s": self.t,
            "orders_total": len(self.orders),
            "orders_delivered": sum(1 for o in self.orders.values() if o["delivered"]),
            "boxes_waiting": len(self.pickup_queue),
            "customers_waiting": self._customers_waiting(),
            "robot_wait_s": [robot["wait_s"] for robot in self.robots],
        }
        if "battery" in self.cfg["robots"]:
            info["robot_battery"] = [robot["battery"] for robot in self.robots]
        return info

    def episode_records(self):
        """Raw facts of the day for the metrics logger (B13). Reads only."""
        return {
            "boxes": [{"route": b["route"], "arrived_s": b["arrived_s"],
                       "stored_s": b["stored_s"]} for b in self.all_boxes],
            "orders": [{"customer_s": o["customer_time"], "delivered_s": o["delivered_s"]}
                       for o in self.orders.values()],
            "robot_distance": [r["distance"] for r in self.robots],
            "robot_wait_s": [r["wait_s"] for r in self.robots],
            "backlog_sum": self.backlog_sum,
            "backlog_max": self.backlog_max,
            "seconds": self.seconds_run,
            "end_time_s": self.t,
        }
