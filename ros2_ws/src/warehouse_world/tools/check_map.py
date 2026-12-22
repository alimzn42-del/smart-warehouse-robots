"""Checks maps/map.yaml (task M7) against shared/layout_spec.yaml. Prints PASS, or FAIL with the problems.

1. Every free-standing shelf must be centred on its layout cell (within MAX_OFFSET_M).
2. Every walkable cell must be seen as free in the map.
So map coordinates equal warehouse coordinates: zero at the bottom-left corner.

Run from the repo root: python3 ros2_ws/src/warehouse_world/tools/check_map.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from shared.layout.loader import NEIGHBOURS, WALKABLE_TYPES, load_layout  # noqa: E402

# Pixel values map_saver writes in trinary mode
OCCUPIED, FREE = 0, 254
MAX_OFFSET_M = 0.10    # 2 map pixels
MIN_FREE_SHARE = 0.9   # share of free pixels in the middle of a walkable cell


def load_map(yaml_path):
    """Image with row 0 at the bottom, and the metres of each pixel centre in x and y."""
    info = yaml.safe_load(yaml_path.read_text())
    # OCCUPIED and FREE are the trinary pixel values without negation
    if info.get("mode", "trinary") != "trinary" or info.get("negate", 0) != 0:
        raise ValueError(f"map must be saved with mode trinary and negate 0, "
                         f"got mode {info.get('mode')}, negate {info.get('negate')}")
    data = (yaml_path.parent / info["image"]).read_bytes()
    header = re.match(rb"P5\s+(?:#[^\n]*\n\s*)*(\d+)\s+(\d+)\s+(\d+)\s", data)
    if header is None:
        raise ValueError(f"{info['image']} is not a binary PGM file")
    width, height = int(header[1]), int(header[2])
    image = np.frombuffer(data, np.uint8, width * height, header.end())
    image = np.flipud(image.reshape(height, width))
    origin_x, origin_y, yaw = info["origin"]
    if yaw != 0:
        raise ValueError(f"origin yaw must be 0, got {yaw}")
    xs = origin_x + (np.arange(width) + 0.5) * info["resolution"]
    ys = origin_y + (np.arange(height) + 0.5) * info["resolution"]
    return image, xs, ys


def window(image, xs, ys, centre, half):
    """Part of the map within `half` metres of the centre, with its pixel coordinates."""
    in_x = np.abs(xs - centre[0]) < half
    in_y = np.abs(ys - centre[1]) < half
    return image[np.ix_(in_y, in_x)], xs[in_x], ys[in_y]


def main():
    layout = load_layout()
    image, xs, ys = load_map(PACKAGE / "maps" / "map.yaml")
    problems, offsets = [], []

    for x, y in layout.cells["shelf_slot"]:
        # Shelves against a wall are seen from one side only, so they have no measurable centre
        if any(layout.type_at(x + dx, y + dy) == "wall" for dx, dy in NEIGHBOURS):
            continue
        centre = layout.cell_center_m(x, y)
        part, part_xs, part_ys = window(image, xs, ys, centre, 0.5 * layout.cell_size)
        # The window is one cell, so a shelf shifted by more than about 0.1 m is cut off at the
        # window edge and its offset is printed too small. The check still fails then, because
        # the walkable cells next to it are no longer free; trust the printed value below 0.1 m only.
        rows, cols = np.nonzero(part == OCCUPIED)
        if len(rows) == 0:
            problems.append(f"shelf ({x}, {y}): not in the map")
            continue
        dx = (part_xs[cols].min() + part_xs[cols].max()) / 2 - centre[0]
        dy = (part_ys[rows].min() + part_ys[rows].max()) / 2 - centre[1]
        offsets.append((dx, dy))
        if max(abs(dx), abs(dy)) > MAX_OFFSET_M:
            problems.append(f"shelf ({x}, {y}): off by ({dx:+.3f}, {dy:+.3f}) m")

    walkable = [cell for name in sorted(WALKABLE_TYPES) for cell in layout.cells.get(name, [])]
    clear = 0
    for x, y in walkable:
        part, _, _ = window(image, xs, ys, layout.cell_center_m(x, y), 0.4 * layout.cell_size)
        share = float(np.mean(part == FREE)) if part.size else 0.0
        if share >= MIN_FREE_SHARE:
            clear += 1
        else:
            problems.append(f"cell ({x}, {y}): only {share:.0%} free")

    if offsets:
        mean_x, mean_y = np.mean(offsets, axis=0)
        print(f"shelves measured: {len(offsets)}, mean offset ({mean_x:+.3f}, {mean_y:+.3f}) m, "
              f"worst {np.abs(offsets).max():.3f} m (limit {MAX_OFFSET_M:.2f} m)")
    print(f"walkable cells free in the map: {clear} of {len(walkable)}")
    if problems:
        print("FAIL")
        for problem in problems:
            print(f" - {problem}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
