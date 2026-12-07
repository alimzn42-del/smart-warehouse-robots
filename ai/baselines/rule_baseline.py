"""Rule baseline for grid env v2 (task B13).

Answers the same decisions as the RL agent, with fixed rules:
- robot: the one that can reach the box first
  (seconds until it is free + walking time from where it will then stand);
- slot level (storage only): the free one with the lowest
  pickup -> slot -> door walking time + handling time of its level, twice.
Ties go to the lower robot / slot-level number. No randomness.

Use: player = RuleBaseline(env); action = player(obs, info)
"""
import numpy as np


class RuleBaseline:
    def __init__(self, env):
        self.env = env.unwrapped
        self.slot_cost = self._slot_costs()

    def __call__(self, _obs, info):
        e = self.env
        allowed = np.flatnonzero(info["action_mask"])
        if info["decision"] == "store":
            free = {int(a) % e.per_robot for a in allowed}
            k = min(free, key=lambda k: (self.slot_cost[k], k))
            targets = [e.pickup_cell]
        else:
            k = int(allowed[0]) % e.per_robot
            targets = self._box_cells(k)
        robot = min(range(e.n_robots), key=lambda r: (self._arrival_s(r, targets), r))
        return robot * e.per_robot + k

    def _slot_costs(self):
        e = self.env
        t = e.cfg["time"]
        costs = []
        for k in range(e.n_slot_levels):
            slot, level = e._slot_of(k)
            to_slot = e._shortest_path(e.pickup_cell, e.layout.access[slot])
            access = to_slot[-1] if to_slot else e.pickup_cell
            to_door = e._shortest_path(access, [e.door_cell])
            walk = (len(to_slot) + len(to_door)) * t["move_cell_s"]
            costs.append(walk + 2 * t["shelf_handling_s"][level])
        return costs

    def _box_cells(self, k):
        e = self.env
        if k == e.pickup_k:
            return [e.pickup_cell]
        slot, _ = e._slot_of(k)
        return e.layout.access[slot]

    def _end_cell(self, r):
        e = self.env
        robot = e.robots[r]
        pos = robot["pos"]
        if robot["parking"]:
            return pos
        for step in robot["plan"]:
            if step[1] is not None:
                pos = step[1]
        for task in robot["queue"]:
            _, pos = e._task_steps(task, pos)
        return pos

    def _arrival_s(self, r, targets):
        e = self.env
        walk = len(e._shortest_path(self._end_cell(r), targets)) * e.cfg["time"]["move_cell_s"]
        return e._remaining_s(r) + walk


