"""M17: walking paths and task times on the layout grid, as in the grid env. No ROS."""

from collections import deque
import math
from pathlib import Path
import sys

from warehouse_brain.warehouse_state import QUEUE, STORED
import yaml


def find_repo_root():
    """Return the repo folder: the first parent folder that holds shared/layout_spec.yaml."""
    for folder in Path(__file__).resolve().parents:
        if (folder / 'shared' / 'layout_spec.yaml').is_file():
            return folder
    raise RuntimeError(f'shared/layout_spec.yaml not found above {__file__}')


REPO_ROOT = find_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.layout.loader import load_layout, NEIGHBOURS, WALKABLE_TYPES  # noqa: E402, I100, I202

# Same times as the env that trained the final model
ENV_CONFIG = REPO_ROOT / 'ai' / 'configs' / 'env_v3.yaml'


class WarehouseGrid:
    """Shortest paths between cells and estimated time of the robot tasks."""

    def __init__(self):
        """Read the layout and the task times."""
        self.layout = load_layout()
        with open(ENV_CONFIG, encoding='utf-8') as f:
            self.time = yaml.safe_load(f)['time']
        self.pickup_cell = self.layout.cells['pickup'][0]
        self.door_cell = self.layout.cells['delivery_door'][0]
        self.access = {f'shelf_{x}_{y}': cells for (x, y), cells in self.layout.access.items()}
        self.walkable = [(x, y) for y in range(self.layout.height)
                         for x in range(self.layout.width)
                         if self.layout.type_at(x, y) in WALKABLE_TYPES]
        self._path_cache = {}

    def cell_at(self, x_m, y_m):
        """Return the walkable cell whose centre is nearest to a position in metres."""
        def distance(cell):
            cx, cy = self.layout.cell_center_m(*cell)
            return math.hypot(cx - x_m, cy - y_m)
        return min(self.walkable, key=distance)

    def path(self, start, targets):
        """Return the cells after start on the shortest path to the nearest target."""
        key = (start, tuple(sorted(targets)))
        if key not in self._path_cache:
            self._path_cache[key] = self._search(start, set(targets))
        return self._path_cache[key]

    def _search(self, start, goal):
        """Breadth-first search over the walkable cells."""
        previous = {start: None}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            if cell in goal:
                path = []
                while cell != start:
                    path.append(cell)
                    cell = previous[cell]
                return path[::-1]
            for dx, dy in NEIGHBOURS:
                nxt = (cell[0] + dx, cell[1] + dy)
                if (0 <= nxt[0] < self.layout.width and 0 <= nxt[1] < self.layout.height
                        and nxt not in previous
                        and self.layout.type_at(*nxt) in WALKABLE_TYPES):
                    previous[nxt] = cell
                    queue.append(nxt)
        raise RuntimeError(f'no path from {start} to {sorted(goal)}')

    def stops(self, state, box):
        """Return what is left of the task of a box: a list of (target cells, work seconds)."""
        stops = []
        if box.state == QUEUE:
            stops.append(([self.pickup_cell], self.time['load_pickup_s']))
        elif box.state == STORED:
            stops.append(self._shelf_stop(state, box.slot))
        if box.slot is None or box.state == STORED:
            stops.append(([self.door_cell], self.time['unload_door_s']))
        else:
            stops.append(self._shelf_stop(state, box.slot))
        return stops

    def _shelf_stop(self, state, slot):
        """Return (access cells, handling seconds) of a slot."""
        shelf, level = state.slots[slot]
        return self.access[shelf], self.time['shelf_handling_s'][level]

    def remaining(self, state, cell, boxes):
        """Return (seconds, end cell) of a robot at cell that still has the tasks of boxes."""
        total = 0
        for box in boxes:
            for targets, work_s in self.stops(state, box):
                path = self.path(cell, targets)
                total += len(path) * self.time['move_cell_s'] + work_s
                cell = path[-1] if path else cell
        return total, cell
