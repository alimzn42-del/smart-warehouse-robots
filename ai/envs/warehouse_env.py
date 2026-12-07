"""Grid env v1 of the smart warehouse (task B8).

One robot stores boxes on shelf slots and retrieves them for customers.
The policy decides one thing: the slot and level of each box that must be
stored (D3). Everything else is a fixed rule, the same for RL and baseline:
routing (D17), task order, shortest paths, door reservation.

Inputs:
- layout: shared/layout_spec.yaml, read through the shared loader
- orders: A4 order generator, format of shared/data_contract.md
- numbers: ai/configs/env_v1.yaml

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
DEFAULT_CONFIG_PATH = REPO_ROOT / "ai" / "configs" / "env_v1.yaml"
SUPPORTED_CONFIG_VERSIONS = {"1.0"}
# A generated day with no box to store has no decision; draw another one, at most this often.
MAX_SCENARIO_DRAWS = 10


def _is_int(v):
    """True for int, not bool (YAML true/false are never numbers)."""
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    """True for a finite int or float, not bool."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load_config(path=DEFAULT_CONFIG_PATH):
    """Read the env config and check that every number is present and valid."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("config_version") not in SUPPORTED_CONFIG_VERSIONS:
        raise ValueError(f"unsupported config_version: {cfg.get('config_version')!r}")

    t = cfg["time"]
    for key in ("move_cell_s", "load_pickup_s", "unload_door_s", "max_episode_s"):
        if not _is_int(t[key]) or t[key] < 1:
            raise ValueError(f"time.{key} must be an int >= 1, got {t[key]!r}")
    handling = t["shelf_handling_s"]
    if (not isinstance(handling, list) or not handling
            or not all(_is_int(v) and v >= 1 for v in handling)):
        raise ValueError(f"time.shelf_handling_s must be a list of ints >= 1, got {handling!r}")

    for key in ("customer_wait_per_min", "box_wait_per_min"):
        w = cfg["reward"][key]
        if not _is_num(w) or w < 0:
            raise ValueError(f"reward.{key} must be a finite number >= 0, got {w!r}")
    if not isinstance(cfg.get("generator_settings"), dict):
        raise ValueError("generator_settings must be a mapping (may be empty)")
    return cfg


class WarehouseEnv(gym.Env):
    """Gymnasium env: one robot, store + retrieve, one decision per stored box."""

    metadata = {"render_modes": []}

    def __init__(self, config_path=DEFAULT_CONFIG_PATH, layout_path=None):
        super().__init__()
        self.cfg = load_config(config_path)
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

        # Actions: one per (slot, level). Action a -> slot a // levels, level a % levels.
        self.slots = sorted(lay.cells["shelf_slot"])
        self.n_actions = len(self.slots) * self.levels
        self.pickup_cell = lay.cells["pickup"][0]
        self.door_cell = lay.cells["delivery_door"][0]
        self.start_cell = sorted(lay.cells["parking"])[0]

        # Scales of the number channels, so they stay between 0 and 1.
        # Taken from the generator settings and the layout, never typed by hand.
        gen = {**DEFAULT_SETTINGS, **self.cfg["generator_settings"]}
        self.time_norm_s, self.coming_norm = self._scales(gen, gen["box_capacity"])
        self.boxes_waiting_norm = self.n_actions
        self.customers_waiting_norm = lay.delivery_door_capacity

        # Channels: 4 static, robot, one per level, same order, 4 numbers.
        self.channel_names = (
            ["blocked", "shelf", "pickup", "door", "robot"]
            + [f"level_{lv}_full" for lv in range(self.levels)]
            + ["same_order", "time_to_customer", "boxes_coming",
               "boxes_waiting", "customers_waiting"]
        )
        self.ch = {name: i for i, name in enumerate(self.channel_names)}
        self.static_layers = self._build_static_layers()

        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(len(self.channel_names), lay.height, lay.width),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self.n_actions)
        self._path_cache = {}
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
                raise ValueError("scenario has no box to store, so there is no decision to make")
        else:
            for _ in range(MAX_SCENARIO_DRAWS):
                scenario_seed = int(self.np_random.integers(0, 2**31 - 1))
                if self._start_day(generate(scenario_seed, self.cfg["generator_settings"])):
                    break
            else:
                raise ValueError(f"{MAX_SCENARIO_DRAWS} generated scenarios in a row had no box "
                                 "to store: check generator_settings")
        return self._observation(), self._info()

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

    def _start_day(self, scenario):
        """Load the scenario and run to the first decision. False if there is none."""
        self.scenario = scenario
        self.box_capacity = scenario["box_capacity"]
        self.events = scenario["events"]
        self.next_event = 0
        self.t = 0
        self.orders = {}
        self.pickup_queue = []
        self.slot_box = [None] * self.n_actions
        self.robot_pos = self.start_cell
        self.plan = deque()
        self.pending_box = None

        status, _ = self._run_until_decision()
        self._done = status != "decision"
        return not self._done

    def step(self, action):
        """Store the pending box at `action`, then run the clock to the next decision."""
        if self._done:
            raise RuntimeError("episode is over: call reset() first")
        action = int(action)
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action {action} is outside 0..{self.n_actions - 1}")
        if self.slot_box[action] is not None:
            raise ValueError(f"action {action} is not allowed: slot level is full")

        self.pending_box["slot"] = action
        self.slot_box[action] = self.pending_box
        self.pending_box = None

        status, reward = self._run_until_decision()
        terminated = status == "terminated"
        truncated = status == "truncated"
        self._done = terminated or truncated
        return self._observation(), reward, terminated, truncated, self._info()

    # ------------------------------------------------------------------
    # Clock
    # ------------------------------------------------------------------
    def _run_until_decision(self):
        """Move the clock one second at a time. Return (status, reward)."""
        reward = 0.0
        while True:
            self._reveal_events()
            self._hand_over()
            self.pending_box = self._find_pending_box()
            if self.pending_box is not None:
                return "decision", reward
            if self._all_delivered():
                return "terminated", reward
            if self.t >= self.cfg["time"]["max_episode_s"]:
                return "truncated", reward

            reward -= self._waiting_cost_per_second()
            self._robot_tick()
            self.t += 1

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
                }
            elif kind == "box_arrived":
                order = self.orders[data["order_id"]]
                order["arrived_boxes"] += 1
                # D17: the route is chosen once, here, from the event order.
                route = "door" if order["customer_time"] is not None else "shelf"
                self.pickup_queue.append({
                    "order_id": data["order_id"],
                    "box_index": data["box_index"],
                    "route": route,
                    "slot": None,
                    "state": "queue",
                })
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

    def _find_pending_box(self):
        """Next shelf box without a slot, if at least one slot level is free.

        Boxes of orders that hold door room come first, so the slot freed by taking
        one of their boxes goes to their own last box (no deadlock, see
        _can_reserve_door). Otherwise the oldest box first.
        """
        if all(box is not None for box in self.slot_box):
            return None
        unslotted = [box for box in self.pickup_queue
                     if box["route"] == "shelf" and box["slot"] is None]
        for box in unslotted:
            if self.orders[box["order_id"]]["door_reserved"]:
                return box
        return unslotted[0] if unslotted else None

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
    # Robot
    # ------------------------------------------------------------------
    # A plan is the list of steps of the robot's current task.
    # Each step is [seconds_left, cell, event, box]:
    # when seconds_left reaches 0, the robot stands on `cell` (if not None)
    # and `event` (if not None) happens to `box`.
    def _robot_tick(self):
        """Advance the robot by one second; pick a new task when idle."""
        if not self.plan:
            self._plan_next_task()
        if not self.plan:
            return
        step = self.plan[0]
        step[0] -= 1
        if step[0] == 0:
            self.plan.popleft()
            _, cell, event, box = step
            if cell is not None:
                self.robot_pos = cell
            if event is not None:
                self._apply_event(event, box)

    def _apply_event(self, event, box):
        """Change the warehouse state at the end of a robot step."""
        if event == "pick_up":            # box leaves the pickup point
            self.pickup_queue.remove(box)
            box["state"] = "carried"
        elif event == "store":            # box placed on its slot level
            box["state"] = "stored"
        elif event == "take":             # box taken from its slot level, slot is free
            self.slot_box[box["slot"]] = None
            box["state"] = "carried"
        elif event == "drop_at_door":     # box left at the delivery door
            box["state"] = "at_door"
            self.orders[box["order_id"]]["at_door"] += 1
        else:
            raise ValueError(f"unknown robot event: {event}")

    def _plan_next_task(self):
        """Task order: waiting customers first (first come first served), then storage."""
        door_used = sum(o["total_boxes"] for o in self.orders.values()
                        if o["door_reserved"] and not o["delivered"])
        capacity = self.layout.delivery_door_capacity
        # First come first served, in event-list order (contract section 2).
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
            if box is None:
                continue
            order["door_reserved"] = True
            if box["state"] == "stored":
                self._plan_retrieve(box)
            else:
                self._plan_direct(box)
            return

        for box in self.pickup_queue:
            if box["route"] == "shelf" and box["slot"] is not None:
                self._plan_store(box)
                return

    def _can_reserve_door(self, order_id):
        """True if the order can reach the door without waiting for a slot nobody frees.

        A box of the order still waiting for a slot is fine only if the order also
        has a box on a slot: taking that box frees a slot, which goes to the waiting
        box first (_find_pending_box). Without this, orders holding door room could
        wait for slots that are held by orders waiting for door room.
        """
        waits_for_slot = any(box["order_id"] == order_id and box["route"] == "shelf"
                             and box["slot"] is None for box in self.pickup_queue)
        on_a_slot = any(box is not None and box["order_id"] == order_id
                        for box in self.slot_box)
        return not waits_for_slot or on_a_slot

    def _next_box_for_door(self, order_id):
        """A stored box of the order, else a direct box of the order at the pickup point."""
        for box in self.slot_box:
            if box is not None and box["order_id"] == order_id and box["state"] == "stored":
                return box
        for box in self.pickup_queue:
            if box["order_id"] == order_id and box["route"] == "door":
                return box
        return None

    def _plan_store(self, box):
        """Pickup point -> load -> slot access cell -> place on the level."""
        slot, level = self._slot_of(box["slot"])
        t = self.cfg["time"]
        self._add_moves([self.pickup_cell])
        self.plan.append([t["load_pickup_s"], None, "pick_up", box])
        self._add_moves(self.layout.access[slot])
        self.plan.append([t["shelf_handling_s"][level], None, "store", box])

    def _plan_retrieve(self, box):
        """Slot access cell -> take from the level -> door -> unload."""
        slot, level = self._slot_of(box["slot"])
        t = self.cfg["time"]
        self._add_moves(self.layout.access[slot])
        self.plan.append([t["shelf_handling_s"][level], None, "take", box])
        self._add_moves([self.door_cell])
        self.plan.append([t["unload_door_s"], None, "drop_at_door", box])

    def _plan_direct(self, box):
        """Pickup point -> load -> door -> unload (D17)."""
        t = self.cfg["time"]
        self._add_moves([self.pickup_cell])
        self.plan.append([t["load_pickup_s"], None, "pick_up", box])
        self._add_moves([self.door_cell])
        self.plan.append([t["unload_door_s"], None, "drop_at_door", box])

    def _add_moves(self, targets):
        """Add one step per cell of the shortest path to the nearest target cell."""
        start = self._plan_end_position()
        for cell in self._shortest_path(start, targets):
            self.plan.append([self.cfg["time"]["move_cell_s"], cell, None, None])

    def _plan_end_position(self):
        """Where the robot will stand when its current plan ends."""
        pos = self.robot_pos
        for _, cell, _, _ in self.plan:
            if cell is not None:
                pos = cell
        return pos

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
    def _slot_of(self, action):
        return self.slots[action // self.levels], action % self.levels

    def action_mask(self):
        """1 = slot level is free (allowed), 0 = full or reserved."""
        return np.array([box is None for box in self.slot_box], dtype=np.int8)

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

    def _observation(self):
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        obs[:4] = self.static_layers
        x, y = self.robot_pos
        obs[self.ch["robot"], y, x] = 1.0
        for action, box in enumerate(self.slot_box):
            if box is None:
                continue
            (sx, sy), level = self._slot_of(action)
            obs[self.ch[f"level_{level}_full"], sy, sx] = 1.0

        info = self._info()
        obs[self.ch["boxes_waiting"]] = min(info["boxes_waiting"] / self.boxes_waiting_norm, 1.0)
        obs[self.ch["customers_waiting"]] = min(
            info["customers_waiting"] / self.customers_waiting_norm, 1.0)

        box = self.pending_box
        if box is not None:
            order = self.orders[box["order_id"]]
            for action, other in enumerate(self.slot_box):
                if other is not None and other["order_id"] == box["order_id"]:
                    (sx, sy), _ = self._slot_of(action)
                    obs[self.ch["same_order"], sy, sx] = 1.0
            # A customer already at the door (contract 3.2: revealed) counts as 0 time left.
            if order["customer_time"] is not None:
                time_left = 0.0
            else:
                time_left = (order["pickup_time_s"] - self.t) / self.time_norm_s
            coming = (order["total_boxes"] - order["arrived_boxes"]) / self.coming_norm
            obs[self.ch["time_to_customer"]] = np.clip(time_left, 0.0, 1.0)
            obs[self.ch["boxes_coming"]] = np.clip(coming, 0.0, 1.0)
        return obs

    def _info(self):
        return {
            "action_mask": self.action_mask(),
            "time_s": self.t,
            "orders_total": len(self.orders),
            "orders_delivered": sum(1 for o in self.orders.values() if o["delivered"]),
            "boxes_waiting": len(self.pickup_queue),
            "customers_waiting": self._customers_waiting(),
        }