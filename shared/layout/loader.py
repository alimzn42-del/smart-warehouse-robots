"""Shared loader for shared/layout_spec.yaml.

Every consumer (grid env, Gazebo world, central brain, evaluation) reads the
layout through this module, never by parsing the grid itself.
"""
from dataclasses import dataclass
from pathlib import Path

import yaml

SUPPORTED_VERSIONS = {"1.1"}
DEFAULT_SPEC_PATH = Path(__file__).resolve().parent.parent / "layout_spec.yaml"
WALKABLE_TYPES = {"free", "pickup", "delivery_door", "parking", "charger"}
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))
AXES = {"x": ((1, 0), (-1, 0)), "y": ((0, 1), (0, -1))}


@dataclass
class Layout:
    width: int
    height: int
    cell_size: float
    types: list
    cells: dict
    access: dict
    shelf_levels: int
    delivery_door_capacity: int
    pickup_queue_capacity: object
    sections: list

    def type_at(self, x, y):
        return self.types[y][x]

    def cell_center_m(self, x, y):
        return ((x + 0.5) * self.cell_size, (y + 0.5) * self.cell_size)

    def section_of(self, x, y):
        for section in self.sections:
            if section["x_min"] <= x <= section["x_max"]:
                return section["name"]
        return None


def load_layout(path=DEFAULT_SPEC_PATH):
    with open(path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)

    version = spec.get("spec_version")
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"unsupported spec_version: {version!r}")

    legend = spec["legend"]
    shelf_access = spec["shelf_access"]
    for char, axis in shelf_access.items():
        if legend.get(char) != "shelf_slot":
            raise ValueError(f"shelf_access key {char!r} is not a shelf_slot character")
        if axis not in AXES:
            raise ValueError(f"shelf_access for {char!r} must be 'x' or 'y', got {axis!r}")
    for char, cell_type in legend.items():
        if cell_type == "shelf_slot" and char not in shelf_access:
            raise ValueError(f"shelf character {char!r} has no shelf_access entry")

    rows = spec["grid"].rstrip("\n").split("\n")
    height = len(rows)
    width = len(rows[0])
    for i, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"grid row {i} has length {len(row)}, expected {width}")

    types = [[None] * width for _ in range(height)]
    cells = {name: [] for name in set(legend.values())}
    shelf_chars = {}
    for row_index, row in enumerate(rows):
        y = height - 1 - row_index
        for x, char in enumerate(row):
            if char not in legend:
                raise ValueError(f"unknown character {char!r} at x={x}, y={y}")
            cell_type = legend[char]
            types[y][x] = cell_type
            cells[cell_type].append((x, y))
            if cell_type == "shelf_slot":
                shelf_chars[(x, y)] = char

    access = {}
    for x, y in cells.get("shelf_slot", []):
        directions = AXES[shelf_access[shelf_chars[(x, y)]]]
        access[(x, y)] = [
            (x + dx, y + dy)
            for dx, dy in directions
            if 0 <= x + dx < width
            and 0 <= y + dy < height
            and types[y + dy][x + dx] == "free"
        ]

    return Layout(
        width=width,
        height=height,
        cell_size=float(spec["cell_size"]),
        types=types,
        cells=cells,
        access=access,
        shelf_levels=spec["shelf_levels"],
        delivery_door_capacity=spec["delivery_door_capacity"],
        pickup_queue_capacity=spec.get("pickup_queue_capacity"),
        sections=spec["sections"],
    )
