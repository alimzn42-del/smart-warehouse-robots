"""Pure-Python battery state tracker for warehouse robots (task A6)."""

import math


class BatteryTracker:
    """Track battery drain by distance moved and charging at charger stations."""

    def __init__(
        self,
        robot_names,
        charger_points,
        max_capacity=100.0,
        drain_per_cell=0.5,
        charge_per_second=2.0,
        low_threshold=20.0,
        charge_until=95.0,
        start_battery=None,
        charger_radius_m=0.6,
        min_move_m=0.01,
        max_move_m=2.0,
    ):
        """Initialize all robots with full (or overridden) battery."""
        self.charger_points = list(charger_points)
        self.max_capacity = float(max_capacity)
        self.drain_per_cell = float(drain_per_cell)
        self.charge_per_second = float(charge_per_second)
        self.low_threshold = float(low_threshold)
        self.charge_until = float(charge_until)
        self.charger_radius_m = float(charger_radius_m)
        self.min_move_m = float(min_move_m)
        self.max_move_m = float(max_move_m)

        initial = self.max_capacity if start_battery is None else float(start_battery)
        initial = max(0.0, min(self.max_capacity, initial))
        self.battery = {name: initial for name in robot_names}
        self.positions = {name: None for name in robot_names}
        self.charging = {name: False for name in robot_names}

    def at_charger(self, name):
        """Return True when the robot is inside a charger zone."""
        pos = self.positions.get(name)
        if pos is None:
            return False
        x, y = pos
        return any(
            math.hypot(x - cx, y - cy) <= self.charger_radius_m
            for cx, cy in self.charger_points
        )

    def update_pose(self, name, x, y):
        """Update robot position and drain battery for real movement."""
        x, y = float(x), float(y)
        prev = self.positions[name]
        if prev is None:
            self.positions[name] = (x, y)
            return
        dist = math.hypot(x - prev[0], y - prev[1])
        if dist < self.min_move_m:
            return
        self.positions[name] = (x, y)
        if dist > self.max_move_m:
            return
        drained = dist * self.drain_per_cell
        self.battery[name] = max(0.0, self.battery[name] - drained)

    def step_charge(self, dt_s):
        """Advance charging by dt_s seconds for robots parked on a charger."""
        if dt_s <= 0.0:
            return
        for name in self.battery:
            if self.at_charger(name):
                self.charging[name] = True
                self.battery[name] = min(
                    self.max_capacity,
                    self.battery[name] + self.charge_per_second * dt_s,
                )
            else:
                self.charging[name] = False

    def fraction(self, name):
        """Return battery level normalized to [0.0, 1.0]."""
        if self.max_capacity <= 0.0:
            return 0.0
        return self.battery[name] / self.max_capacity

    def is_low(self, name):
        """Return True when battery is strictly below low_threshold."""
        return self.battery[name] < self.low_threshold

    def is_charged(self, name):
        """Return True when battery reached charge_until."""
        return self.battery[name] >= self.charge_until

    def is_full(self, name):
        """Return True when battery is effectively full."""
        return self.battery[name] >= self.max_capacity - 1e-6
