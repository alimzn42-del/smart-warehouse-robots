"""Generates the SDF world of the warehouse from shared/layout_spec.yaml (task M6).

The layout is read only through shared/layout/loader.py. This script writes:
  worlds/warehouse.sdf
  models/wall_block/model.config and model.sdf
  models/shelf/model.config and model.sdf
  models/edge_gate/model.config and model.sdf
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
PANEL_THICKNESS_M = 0.02       # closed sides of the lowest level, so the lidar sees a solid shelf
GATE_THICKNESS_M = 0.05        # closes the pickup and door openings on the outer edge of the cell
GATE_HEIGHT_M = 0.5            # above the TB4 lidar, below a person's hip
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
CHARGER_COLOR = (0.9, 0.7, 0.1)    # Yellow
GATE_COLOR = (0.9, 0.9, 0.9)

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


def solid_part(name, sx, sy, sz, cz, cx=0.0, cy=0.0):
    """The same box as a collision and as a visual. The Gazebo lidar (gpu_lidar) sees only visuals,
    the physics sees only collisions, so an obstacle needs both."""
    return [box_part("collision", f"{name}_collision", sx, sy, sz, cz, None, cx, cy),
            box_part("visual", name, sx, sy, sz, cz, SHELF_COLOR, cx, cy)]


def shelf(layout):
    """A rack: 4 posts, one board under each level and one on top, and closed sides on the lowest
    level. The sides make the shelf a solid square for the lidar (so SLAM and Nav2 see an obstacle,
    not four posts) and for the robot; the inside stays empty so a box can rest on each board."""
    side = layout.cell_size * SHELF_FOOTPRINT_RATIO
    total = layout.shelf_levels * LEVEL_HEIGHT_M
    parts = []
    offset = side / 2 - POST_SIZE_M / 2
    corners = ((-offset, -offset), (offset, -offset), (-offset, offset), (offset, offset))
    for i, (px, py) in enumerate(corners, start=1):
        parts += solid_part(f"post_{i}", POST_SIZE_M, POST_SIZE_M, total, total / 2, px, py)
    for level in range(layout.shelf_levels + 1):      # one board under each level and one on top
        z = min(level * LEVEL_HEIGHT_M + BOARD_THICKNESS_M / 2, total - BOARD_THICKNESS_M / 2)
        parts += solid_part(f"board_{level + 1}", side, side, BOARD_THICKNESS_M, z)
    p = side / 2 - PANEL_THICKNESS_M / 2
    for i, (sx, sy, px, py) in enumerate(((side, PANEL_THICKNESS_M, 0, -p), (side, PANEL_THICKNESS_M, 0, p),
                                          (PANEL_THICKNESS_M, side, -p, 0), (PANEL_THICKNESS_M, side, p, 0)),
                                         start=1):
        parts += solid_part(f"panel_{i}", sx, sy, LEVEL_HEIGHT_M, LEVEL_HEIGHT_M / 2, px, py)
    return model_sdf("shelf", parts)


def edge_gate(layout):
    """A low barrier one cell long, lying along y. Closes an opening in the outer wall."""
    c = layout.cell_size
    return model_sdf("edge_gate", [
        box_part("collision", "collision", GATE_THICKNESS_M, c, GATE_HEIGHT_M, GATE_HEIGHT_M / 2),
        box_part("visual", "visual", GATE_THICKNESS_M, c, GATE_HEIGHT_M, GATE_HEIGHT_M / 2, GATE_COLOR),
    ])


def gate_poses(layout):
    """For each pickup or door cell on the grid border: (x, y, gate x m, gate y m, yaw).
    The gate stands inside the cell on its outer edge, so the map has no obstacle at a negative
    coordinate and the cell centre stays reachable."""
    c, t = layout.cell_size, GATE_THICKNESS_M
    gates = []
    for cell_type in ("pickup", "delivery_door"):
        for x, y in sorted(layout.cells.get(cell_type, []), key=lambda cell: (cell[1], cell[0])):
            if x == 0:
                gates.append((x, y, x * c + t / 2, (y + 0.5) * c, 0.0))
            elif x == layout.width - 1:
                gates.append((x, y, (x + 1) * c - t / 2, (y + 0.5) * c, 0.0))
            elif y == 0:
                gates.append((x, y, (x + 0.5) * c, y * c + t / 2, 1.5708))
            elif y == layout.height - 1:
                gates.append((x, y, (x + 0.5) * c, (y + 1) * c - t / 2, 1.5708))
    return gates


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


def include(model, name, x, y, yaw=0.0):
    return (f"    <include>\n      <uri>model://{model}</uri>\n      <name>{name}</name>\n"
            f"      <pose>{fmt(x)} {fmt(y)} 0 0 0 {fmt(yaw)}</pose>\n    </include>")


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

    # 2. Gates that close the pickup and door openings in the outer wall
    for x, y, gx, gy, yaw in gate_poses(layout):
        includes.append(include("edge_gate", f"gate_{x}_{y}", gx, gy, yaw))

    # 3. Floor Markers for B5
    markers = [
        ("keepout_marker", "keepout", "keepout"),
        ("parking_marker", "parking", "parking"),
        ("pickup_marker", "pickup", "pickup"),
        ("door_marker", "door", "delivery_door"),
        ("charger_marker", "charger", "charger"),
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
        models / "edge_gate" / "model.sdf": edge_gate(layout),
        models / "edge_gate" / "model.config": model_config("edge_gate", "Low barrier that closes the pickup or door opening in the outer wall."),
        
        # Floor Markers (Visual Only)
        models / "keepout_marker" / "model.sdf": floor_marker("keepout_marker", KEEPOUT_COLOR, layout.cell_size),
        models / "keepout_marker" / "model.config": model_config("keepout_marker", "Red floor marker for keepout zone."),
        
        models / "parking_marker" / "model.sdf": floor_marker("parking_marker", PARKING_COLOR, layout.cell_size),
        models / "parking_marker" / "model.config": model_config("parking_marker", "Dark grey floor marker for parking."),
        
        models / "pickup_marker" / "model.sdf": floor_marker("pickup_marker", PICKUP_COLOR, layout.cell_size),
        models / "pickup_marker" / "model.config": model_config("pickup_marker", "Green floor marker for pickup station."),
        
        models / "door_marker" / "model.sdf": floor_marker("door_marker", DOOR_COLOR, layout.cell_size),
        models / "door_marker" / "model.config": model_config("door_marker", "Blue floor marker for delivery door."),

        models / "charger_marker" / "model.sdf": floor_marker("charger_marker", CHARGER_COLOR, layout.cell_size),
        models / "charger_marker" / "model.config": model_config("charger_marker", "Yellow floor marker for charger."),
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
