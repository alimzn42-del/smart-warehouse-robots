"""Checks worlds/warehouse.sdf against shared/layout_spec.yaml. Prints PASS, or FAIL with the problems.

Every wall and shelf must sit at cell_center_m() of a cell of that type, and the sets of cells must
be equal (so nothing is missing, nothing is extra, and the pickup and door cells stay free).
Each pickup or door cell on the grid border must have a gate on its outer edge, so the building is
closed. The shelf must fit in its cell and have closed sides that both the lidar and the physics see.

Run from the repo root: python3 ros2_ws/src/warehouse_world/tools/check_world.py
"""
import math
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
    "model://charger_marker": ("charger", "charger"),
}
KINDS = {**REQUIRED_KINDS, **OPTIONAL_KINDS}
NAME = re.compile(r"^(wall|shelf|keepout|parking|pickup|door|charger)_(\d+)_(\d+)$")
GATE_URI = "model://edge_gate"
GATE_NAME = re.compile(r"^gate_(\d+)_(\d+)$")
YAW_TOLERANCE = 1e-3


def expected_gates(layout):
    """{(x, y): (x m, y m, yaw)} for each pickup or door cell on the grid border: the middle of its
    outer edge (the gate's thickness is checked separately, so only the line it stands on matters)."""
    c, gates = layout.cell_size, {}
    for cell_type in ("pickup", "delivery_door"):
        for x, y in layout.cells.get(cell_type, []):
            if x == 0:
                gates[(x, y)] = (0.0, (y + 0.5) * c, 0.0)
            elif x == layout.width - 1:
                gates[(x, y)] = ((x + 1) * c, (y + 0.5) * c, 0.0)
            elif y == 0:
                gates[(x, y)] = ((x + 0.5) * c, 0.0, math.pi / 2)
            elif y == layout.height - 1:
                gates[(x, y)] = ((x + 0.5) * c, (y + 1) * c, math.pi / 2)
    return gates


def boxes(model_path, tag, problems):
    """{name: (pose [x y z ...], size [sx sy sz])} of the box geometries with this tag."""
    root = ET.parse(model_path).getroot()
    found = {}
    for e in root.iter(tag):
        size = (e.findtext("geometry/box/size") or "").split()
        if len(size) != 3:
            problems.append(f"{model_path.parent.name}: {tag} {e.get('name')} has no box size")
            continue
        pose = [float(v) for v in (e.findtext("pose") or "0 0 0 0 0 0").split()]
        found[e.get("name")] = (pose, [float(v) for v in size])
    return found


def footprint(parts):
    """Width and depth of the smallest centred rectangle that holds all the parts."""
    return (max((2 * abs(p[0]) + s[0] for p, s in parts.values()), default=0.0),
            max((2 * abs(p[1]) + s[1] for p, s in parts.values()), default=0.0))


def check(layout):
    problems = []
    root = ET.parse(PACKAGE / "worlds" / "warehouse.sdf").getroot()
    found = {cell_type: set() for _, cell_type in KINDS.values()}
    names = set()
    poses = {}
    gates_wanted, gates_found = expected_gates(layout), set()

    for inc in root.iter("include"):
        uri, name = inc.findtext("uri"), inc.findtext("name")
        if uri == GATE_URI:
            match = GATE_NAME.match(name or "")
            pose_text = inc.findtext("pose")
            if not match or pose_text is None:
                problems.append(f"include {name}: a gate needs the name gate_<x>_<y> and a <pose>")
                continue
            cell = (int(match.group(1)), int(match.group(2)))
            if cell not in gates_wanted:
                problems.append(f"{name}: no pickup or door opening at {cell}")
                continue
            pose = [float(v) for v in pose_text.split()]
            ex, ey, eyaw = gates_wanted[cell]
            on_edge = abs(pose[0] - ex) if eyaw == 0.0 else abs(pose[1] - ey)
            along = abs(pose[1] - ey) if eyaw == 0.0 else abs(pose[0] - ex)
            if len(pose) != 6 or on_edge > 0.1 * layout.cell_size or along > TOLERANCE \
                    or abs(pose[5] - eyaw) > YAW_TOLERANCE:
                problems.append(f"{name}: pose {pose} is not on the outer edge of cell {cell}")
            gates_found.add(cell)
            continue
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

    missing_gates = sorted(set(gates_wanted) - gates_found)
    if missing_gates:
        problems.append(f"openings without a gate (the building is open): {missing_gates}")

    c = layout.cell_size
    wall = list(boxes(PACKAGE / "models" / "wall_block" / "model.sdf", "collision", problems).values())
    if len(wall) != 1 or abs(wall[0][1][0] - c) > TOLERANCE or abs(wall[0][1][1] - c) > TOLERANCE:
        problems.append(f"wall_block footprint is {wall}, expected one box {c} x {c}")

    shelf_sdf = PACKAGE / "models" / "shelf" / "model.sdf"
    visuals = boxes(shelf_sdf, "visual", problems)
    collisions = boxes(shelf_sdf, "collision", problems)
    boards = [n for n in visuals if n.startswith("board_")]
    if len(boards) != layout.shelf_levels + 1:
        problems.append(f"shelf has {len(boards)} boards, expected {layout.shelf_levels + 1} "
                        f"(one per level plus the top)")
    # The lidar (gpu_lidar) sees visuals and the robot hits collisions: both must close the shelf.
    for tag, parts in (("visual", visuals), ("collision", collisions)):
        panels = [n for n in parts if n.startswith("panel_")]
        if len(panels) != 4:
            problems.append(f"shelf has {len(panels)} side panel {tag}s, expected 4 (closed sides)")
    size = footprint(collisions)
    if size[0] > c + TOLERANCE or size[1] > c + TOLERANCE:
        problems.append(f"the shelf ({size[0]} x {size[1]} m) is larger than the cell")
    return problems, found, poses, size, gates_found


def main():
    layout = load_layout()
    problems, found, poses, size, gates = check(layout)
    print(f"walls: {len(found['wall'])} (spec {len(layout.cells['wall'])}), "
          f"shelves: {len(found['shelf_slot'])} (spec {len(layout.cells['shelf_slot'])})")
    
    # Report markers as optional (for B5)
    print(f"gates closing the openings: {len(gates)} {sorted(gates)}")
    for m in ["pickup", "delivery_door", "parking", "keepout", "charger"]:
        count = len(found.get(m, set()))
        print(f"{m} markers: {count} (optional, can be removed by B5)")
    if "shelf_1_1" in poses:
        print(f"shelf_1_1 is at {poses['shelf_1_1']} m (cell (1, 1) centre)")
    print(f"shelf footprint {size[0]:g} x {size[1]:g} m, cell {layout.cell_size} m")
    if problems:
        print("FAIL")
        for p in problems:
            print(f" - {p}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
