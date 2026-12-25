"""M17: rule policy, the same rules as the grid baseline (ai/baselines/rule_baseline.py)."""

# Robot: the one that reaches the box first (time until it is free + walking time).
# Slot: the free one with the shortest pickup -> slot -> door trip, handling time included.
# The trained model (B20) replaces this class and keeps the same two methods.


class RulePolicy:
    """Choose the robot and the storage slot with fixed rules."""

    def __init__(self, grid, slots):
        """Compute the cost of every slot once."""
        self.grid = grid
        self.slot_cost = [self._cost(shelf, level) for shelf, level in slots]

    def _cost(self, shelf, level):
        """Return the seconds of the trip pickup -> slot -> door, with handling twice."""
        grid = self.grid
        to_slot = grid.path(grid.pickup_cell, grid.access[shelf])
        stop = to_slot[-1] if to_slot else grid.pickup_cell
        to_door = grid.path(stop, [grid.door_cell])
        walk_s = (len(to_slot) + len(to_door)) * grid.time['move_cell_s']
        return walk_s + 2 * grid.time['shelf_handling_s'][level]

    def choose(self, state, kind, box, robots, charging_info=None):
        """Return (robot name, slot). The slot is None for a door task."""
        # robots: name -> (cell, boxes of its current and queued tasks, in order)
        # charging_info: optional name -> (extra_s, start_cell_or_None)
        targets = self.grid.stops(state, box)[0][0]

        def arrival_s(name):
            cell, boxes = robots[name]
            extra_s, start_cell = (0.0, None) if not charging_info else charging_info.get(
                name, (0.0, None))
            busy_s, end = self.grid.remaining(state, start_cell or cell, boxes)
            walk_s = len(self.grid.path(end, targets)) * self.grid.time['move_cell_s']
            return extra_s + busy_s + walk_s

        robot = min(robots, key=arrival_s)
        slot = self.choose_slot(state, box) if kind == 'store' else None
        return robot, slot

    def choose_slot(self, state, box, banned=()):
        """Return the cheapest free slot that is not banned, or None if there is none."""
        free = [k for k in state.free_slots() if k not in banned]
        return min(free, key=lambda k: (self.slot_cost[k], k), default=None)
