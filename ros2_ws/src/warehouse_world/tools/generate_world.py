"""Generates the SDF world of the warehouse from shared/layout_spec.yaml (task M6).

The layout is read only through shared/layout/loader.py. This script writes:
  worlds/warehouse.sdf
  models/wall_block/model.config and model.sdf
  models/shelf/model.config and model.sdf
  models/*_marker/model.config and model.sdf
Same spec + same settings below -> byte-identical files.

Run from the repo root:
  python3 ros2_ws/src/warehouse_world/tools/generate_world.py           # write the files
  python3 ros2_ws/src/warehouse_world/tools/generate_world.py --check   # compare with the files on disk
"""
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from shared.layout.loader import load_layout  # noqa: E402

# ---- design decisions of M6 (only the look of the models; the layout comes from the spec) ----
WORLD_NAME = "warehouse"
WALL_HEIGHT_M = 2.0
LEVEL_HEIGHT_M = 0.6           # distance between two boards (one level)
BOARD_THICKNESS_M = 0.04
POST_SIZE_M = 0.05
SHELF_FOOTPRINT_RATIO = 0.8    # shelf size as a share of the cell; also widens the one-cell aisles

WALL_COLOR = (0.35, 0.35, 0.35)
SHELF_COLOR = (0.78, 0.63, 0.40)
GROUND_COLOR = (0.55, 0.58, 0.62)

# Floor markers to help B5 (visual only, no collision)
MARKER_THICKNESS_M = 0.02
KEEPOUT_COLOR = (0.8, 0.1, 0.1)    # Red
PARKING_COLOR = (0.2, 0.2, 0.2)    # Dark grey
PICKUP_COLOR = (0.1, 0.7, 0.1)     # Green
DOOR_COLOR = (0.1, 0.2, 0.8)       # Blue

# Physics and systems copied from nav2_minimal_tb4_sim/worlds/depot.sdf (the world that works on our machines).
PHYSICS = """    <physics name="1ms" type="ode">
      <max_step_size>0.003</max_step_size>
      <real_time_update_rate>1000.0</real_time_update_rate>
      <real_time_factor>1.0</real_time_factor>
    </physics>"""

PLUGINS = """    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>"""


def fmt(value):
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def material(color):
    c = f"{fmt(color[0])} {fmt(color[1])} {fmt(color[2])} 1"
    return f"<material><ambient>{c}</ambient><diffuse>{c}</diffuse></material>"


def box_part(tag, name, sx, sy, sz, cz, color=None, cx=0.0, cy=0.0):
    """A collision or visual box, centred at height cz above the model origin."""
    lines = [f'      <{tag} name="{name}">',
             f"        <pose>{fmt(cx)} {fmt(cy)} {fmt(cz)} 0 0 0</pose>",
             f"        <geometry><box><size>{fmt(sx)} {fmt(sy)} {fmt(sz)}</size></box></geometry>"]
    if color:
        lines.append("        " + material(color))
    lines.append(f"      </{tag}>")
    return "\n".join(lines)


def model_sdf(name, parts):
    body = "\n".join(parts)
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="link">
{body}
    </link>
  </model>
</sdf>
"""


def model_config(name, description):
    return f"""<?xml version="1.0"?>
<model>
  <name>{name}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>{description}</description>
</model>
"""


def wall_block(layout):
    c = layout.cell_size
    return model_sdf("wall_block", [
        box_part("collision", "collision", c, c, WALL_HEIGHT_M, WALL_HEIGHT_M / 2),
        box_part("visual", "visual", c, c, WALL_HEIGHT_M, WALL_HEIGHT_M / 2, WALL_COLOR),
    ])


def shelf(layout):
    """An open rack: 4 thin posts and thin boards. One invisible box gives it a solid collision."""
    side = layout.cell_size * SHELF_FOOTPRINT_RATIO
    total = layout.shelf_levels * LEVEL_HEIGHT_M
    parts = [box_part("collision", "body_collision", side, side, total, total / 2)]
    offset = side / 2 - POST_SIZE_M / 2
    corners = ((-offset, -offset), (offset, -offset), (-offset, offset), (offset, offset))
    for i, (px, py) in enumerate(corners, start=1):
        parts.append(box_part("visual", f"post_{i}", POST_SIZE_M, POST_SIZE_M, total, total / 2,
                              SHELF_COLOR, px, py))
    for level in range(layout.shelf_levels + 1):      # one board under each level and one on top
        z = min(level * LEVEL_HEIGHT_M + BOARD_THICKNESS_M / 2, total - BOARD_THICKNESS_M / 2)
        parts.append(box_part("visual", f"board_{level + 1}", side, side, BOARD_THICKNESS_M, z,
                              SHELF_COLOR))
    return model_sdf("shelf", parts)


def floor_marker(name, color, size):
    """A flat visual box on the ground, no collision to avoid affecting Nav2."""
    body = box_part("visual", "visual", size, size, MARKER_THICKNESS_M, MARKER_THICKNESS_M / 2, color)
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="link">
{body}
    </link>
  </model>
</sdf>
"""


def include(model, name, x, y):
    return (f"    <include>\n      <uri>model://{model}</uri>\n      <name>{name}</name>\n"
            f"      <pose>{fmt(x)} {fmt(y)} 0 0 0 0</pose>\n    </include>")


def world(layout):
    width_m = layout.width * layout.cell_size
    height_m = layout.height * layout.cell_size
    cx, cy = width_m / 2, height_m / 2
    ground = 4 * max(width_m, height_m)
    plane = f"<plane><normal>0 0 1</normal><size>{fmt(ground)} {fmt(ground)}</size></plane>"

    includes = []
    # 1. Walls and Shelves
    for model, prefix, cell_type in (("wall_block", "wall", "wall"), ("shelf", "shelf", "shelf_slot")):
        for x, y in sorted(layout.cells[cell_type], key=lambda cell: (cell[1], cell[0])):
            px, py = layout.cell_center_m(x, y)
            includes.append(include(model, f"{prefix}_{x}_{y}", px, py))

    # 2. Floor Markers for B5
    markers = [
        ("keepout_marker", "keepout", "keepout"),
        ("parking_marker", "parking", "parking"),
        ("pickup_marker", "pickup", "pickup"),
        ("door_marker", "door", "delivery_door")
    ]
    for model, prefix, cell_type in markers:
        if cell_type in layout.cells:
            for x, y in sorted(layout.cells[cell_type], key=lambda cell: (cell[1], cell[0])):
                px, py = layout.cell_center_m(x, y)
                includes.append(include(model, f"{prefix}_{x}_{y}", px, py))

    return f"""<?xml version="1.0"?>
<!-- Generated by tools/generate_world.py from shared/layout_spec.yaml. Do not edit by hand. -->
<sdf version="1.9">
  <world name="{WORLD_NAME}">
{PHYSICS}
{PLUGINS}
    <scene>
      <grid>true</grid>
      <ambient>0.6 0.6 0.6 1</ambient>
      <background>0.7 0.7 0.7 1</background>
    </scene>
    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows>
      <pose>{fmt(cx)} {fmt(cy)} 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.5 0.1 -0.9</direction>
    </light>
    <model name="ground_plane">
      <static>true</static>
      <pose>{fmt(cx)} {fmt(cy)} 0 0 0 0</pose>
      <link name="link">
        <collision name="collision"><geometry>{plane}</geometry></collision>
        <visual name="visual"><geometry>{plane}</geometry>{material(GROUND_COLOR)}</visual>
      </link>
    </model>
{chr(10).join(includes)}
  </world>
</sdf>
"""


def build_files(layout):
    models = PACKAGE / "models"
    return {
        PACKAGE / "worlds" / "warehouse.sdf": world(layout),
        models / "wall_block" / "model.sdf": wall_block(layout),
        models / "wall_block" / "model.config": model_config("wall_block", "One wall cell, a solid box the size of a grid cell."),
        models / "shelf" / "model.sdf": shelf(layout),
        models / "shelf" / "model.config": model_config("shelf", "One shelf slot with shelf_levels stacked levels."),
        
        # Floor Markers (Visual Only)
        models / "keepout_marker" / "model.sdf": floor_marker("keepout_marker", KEEPOUT_COLOR, layout.cell_size),
        models / "keepout_marker" / "model.config": model_config("keepout_marker", "Red floor marker for keepout zone."),
        
        models / "parking_marker" / "model.sdf": floor_marker("parking_marker", PARKING_COLOR, layout.cell_size),
        models / "parking_marker" / "model.config": model_config("parking_marker", "Dark grey floor marker for parking."),
        
        models / "pickup_marker" / "model.sdf": floor_marker("pickup_marker", PICKUP_COLOR, layout.cell_size),
        models / "pickup_marker" / "model.config": model_config("pickup_marker", "Green floor marker for pickup station."),
        
        models / "door_marker" / "model.sdf": floor_marker("door_marker", DOOR_COLOR, layout.cell_size),
        models / "door_marker" / "model.config": model_config("door_marker", "Blue floor marker for delivery door."),
    }


def main(argv):
    files = build_files(load_layout())
    if "--check" in argv:
        different = [p for p, text in files.items()
                     if not p.exists() or p.read_text(encoding="utf-8") != text]
        for p in different:
            print(f"DIFFERENT: {p.relative_to(REPO)}")
        print("PASS: files on disk equal a fresh generation" if not different else "FAIL")
        return 1 if different else 0
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"wrote {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
