"""Checks worlds/warehouse.sdf against shared/layout_spec.yaml. Prints PASS, or FAIL with the problems.

Every wall and shelf must sit at cell_center_m() of a cell of that type, and the sets of cells must
be equal (so nothing is missing, nothing is extra, and the pickup and door openings stay open).

Run from the repo root: python3 ros2_ws/src/warehouse_world/tools/check_world.py
"""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from shared.layout.loader import load_layout  # noqa: E402

TOLERANCE = 1e-6
REQUIRED_KINDS = {
    "model://wall_block": ("wall", "wall"),
    "model://shelf": ("shelf", "shelf_slot"),
}
OPTIONAL_KINDS = {
    "model://keepout_marker": ("keepout", "keepout"),
    "model://parking_marker": ("parking", "parking"),
    "model://pickup_marker": ("pickup", "pickup"),
    "model://door_marker": ("door", "delivery_door"),
}
KINDS = {**REQUIRED_KINDS, **OPTIONAL_KINDS}
NAME = re.compile(r"^(wall|shelf|keepout|parking|pickup|door)_(\d+)_(\d+)$")


def box_sizes(model_path, tag, problems):
    root = ET.parse(model_path).getroot()
    sizes = []
    for e in root.iter(tag):
        size = (e.findtext("geometry/box/size") or "").split()
        if len(size) != 3:
            problems.append(f"{model_path.parent.name}: {tag} {e.get('name')} has no box size")
            continue
        sizes.append([float(v) for v in size])
    return sizes


def check(layout):
    problems = []
    root = ET.parse(PACKAGE / "worlds" / "warehouse.sdf").getroot()
    found = {cell_type: set() for _, cell_type in KINDS.values()}
    names = set()
    poses = {}

    for inc in root.iter("include"):
        uri, name = inc.findtext("uri"), inc.findtext("name")
        if uri not in KINDS:
            problems.append(f"include {name}: unknown uri {uri}")
            continue
        prefix, cell_type = KINDS[uri]
        match = NAME.match(name or "")
        if not match or match.group(1) != prefix:
            problems.append(f"include {name}: name must be {prefix}_<x>_<y>")
            continue
        if name in names:
            problems.append(f"include {name}: name is not unique")
        names.add(name)
        x, y = int(match.group(2)), int(match.group(3))
        if not (0 <= x < layout.width and 0 <= y < layout.height):
            problems.append(f"{name}: cell outside the grid")
            continue
        if layout.type_at(x, y) != cell_type:
            problems.append(f"{name}: cell ({x}, {y}) is {layout.type_at(x, y)}, expected {cell_type}")
        pose_text = inc.findtext("pose")
        if pose_text is None:
            problems.append(f"{name}: include has no <pose>")
            continue
        pose = [float(v) for v in pose_text.split()]
        expected = list(layout.cell_center_m(x, y)) + [0.0, 0.0, 0.0, 0.0]
        if len(pose) != 6 or any(abs(a - b) > TOLERANCE for a, b in zip(pose, expected)):
            problems.append(f"{name}: pose {pose} is not {expected}")
        found[cell_type].add((x, y))
        poses[name] = pose[:2]

    # Walls and shelves are strictly required.
    for _, cell_type in REQUIRED_KINDS.values():
        wanted = set(layout.cells[cell_type])
        missing, extra = sorted(wanted - found[cell_type]), sorted(found[cell_type] - wanted)
        if missing:
            problems.append(f"{cell_type}: missing cells {missing}")
        if extra:
            problems.append(f"{cell_type}: extra cells {extra}")

    c = layout.cell_size
    wall = box_sizes(PACKAGE / "models" / "wall_block" / "model.sdf", "collision", problems)
    if len(wall) != 1 or abs(wall[0][0] - c) > TOLERANCE or abs(wall[0][1] - c) > TOLERANCE:
        problems.append(f"wall_block footprint is {wall}, expected one box {c} x {c}")
    shelf_root = ET.parse(PACKAGE / "models" / "shelf" / "model.sdf").getroot()
    boards = [e for e in shelf_root.iter("visual") if e.get("name", "").startswith("board_")]
    if len(boards) != layout.shelf_levels + 1:
        problems.append(f"shelf has {len(boards)} boards, expected {layout.shelf_levels + 1} "
                        f"(one per level plus the top)")
    levels = box_sizes(PACKAGE / "models" / "shelf" / "model.sdf", "collision", problems)
    if len(levels) != 1:
        problems.append(f"shelf must have one collision box, found {len(levels)}")
    if any(s[0] > c + TOLERANCE or s[1] > c + TOLERANCE for s in levels):
        problems.append("the shelf is larger than the cell")
    return problems, found, poses, levels


def main():
    layout = load_layout()
    problems, found, poses, levels = check(layout)
    print(f"walls: {len(found['wall'])} (spec {len(layout.cells['wall'])}), "
          f"shelves: {len(found['shelf_slot'])} (spec {len(layout.cells['shelf_slot'])})")
    
    # Report markers as optional (for B5)
    for m in ["pickup", "delivery_door", "parking", "keepout"]:
        count = len(found.get(m, set()))
        print(f"{m} markers: {count} (optional, can be removed by B5)")
    if "shelf_1_1" in poses:
        print(f"shelf_1_1 is at {poses['shelf_1_1']} m (cell (1, 1) centre)")
    if levels:
        print(f"shelf footprint {levels[0][0]} x {levels[0][1]} m, cell {layout.cell_size} m")
    if problems:
        print("FAIL")
        for p in problems:
            print(f" - {p}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
