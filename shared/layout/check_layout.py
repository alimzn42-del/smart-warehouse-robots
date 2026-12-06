"""Checks shared/layout_spec.yaml. Prints PASS, or FAIL with the list of problems.

Run: python3 shared/layout/check_layout.py
"""
import sys
from collections import deque

from loader import NEIGHBOURS, WALKABLE_TYPES, load_layout

EXPECTED_COUNTS = {"pickup": 1, "delivery_door": 1, "parking": 3, "charger": 2}
EXPECTED_TWO_SIDED = 2


def flood(layout, start):
    seen = {start}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in NEIGHBOURS:
            nx, ny = x + dx, y + dy
            if (0 <= nx < layout.width and 0 <= ny < layout.height
                    and (nx, ny) not in seen
                    and layout.type_at(nx, ny) in WALKABLE_TYPES):
                seen.add((nx, ny))
                queue.append((nx, ny))
    return seen


def check(layout):
    problems = []
    w, h = layout.width, layout.height

    for x in range(w):
        for y in range(h):
            on_border = x in (0, w - 1) or y in (0, h - 1)
            t = layout.type_at(x, y)
            if on_border and t not in ("wall", "pickup", "delivery_door"):
                problems.append(f"border cell ({x}, {y}) is {t}")

    for t, n in EXPECTED_COUNTS.items():
        found = len(layout.cells.get(t, []))
        if found != n:
            problems.append(f"{t}: found {found}, expected {n}")

    for slot, cells in layout.access.items():
        if not cells:
            problems.append(f"shelf slot {slot} has no access cell")

    two_sided = [slot for slot, cells in layout.access.items() if len(cells) == 2]
    if len(two_sided) != EXPECTED_TWO_SIDED:
        problems.append(
            f"slots with two access cells: found {len(two_sided)}, "
            f"expected {EXPECTED_TWO_SIDED}: {sorted(two_sided)}"
        )

    targets = set()
    for cells in layout.access.values():
        targets.update(cells)
    for t in ("pickup", "delivery_door", "parking", "charger"):
        targets.update(layout.cells.get(t, []))
    if targets:
        start = sorted(targets)[0]
        missing = sorted(targets - flood(layout, start))
        if missing:
            problems.append(f"not connected to {start}: {missing}")

    covered = [0] * w
    for section in layout.sections:
        lo, hi = section["x_min"], section["x_max"]
        if not 0 <= lo <= hi < w:
            problems.append(f"section {section['name']}: x {lo}..{hi} not inside 0..{w - 1}")
            continue
        for x in range(lo, hi + 1):
            covered[x] += 1
    gaps = [x for x, n in enumerate(covered) if n == 0]
    overlaps = [x for x, n in enumerate(covered) if n > 1]
    if gaps:
        problems.append(f"no section covers x = {gaps}")
    if overlaps:
        problems.append(f"sections overlap at x = {overlaps}")

    pickups = layout.cells.get("pickup", [])
    doors = layout.cells.get("delivery_door", [])
    if pickups and pickups[0][0] != 0:
        problems.append(f"pickup at {pickups[0]}, expected x = 0")
    if doors and doors[0][0] != w - 1:
        problems.append(f"delivery door at {doors[0]}, expected x = {w - 1}")
    parking = layout.cells.get("parking", [])
    chargers = layout.cells.get("charger", [])
    if parking and chargers:
        if min(y for _, y in parking) <= max(y for _, y in chargers):
            problems.append("parking is not above the chargers: grid may be flipped")

    return problems


def main():
    try:
        layout = load_layout()
    except ValueError as error:
        print("FAIL")
        print(f" - {error}")
        sys.exit(1)

    slots = len(layout.cells.get("shelf_slot", []))
    print(f"grid: {layout.width} x {layout.height} cells, cell_size {layout.cell_size} m")
    print(f"shelf slots: {slots}, capacity: {slots * layout.shelf_levels} boxes")

    problems = check(layout)
    if problems:
        print("FAIL")
        for problem in problems:
            print(f" - {problem}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
