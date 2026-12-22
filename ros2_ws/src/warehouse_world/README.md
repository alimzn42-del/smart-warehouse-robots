# Warehouse World (Task M6)

This package contains the SDF world for the warehouse, generated entirely from `shared/layout_spec.yaml`. 

## 📁 Package Structure
- `tools/generate_world.py`: Reads the spec via `shared/layout/loader.py` and generates the SDF world and models. Do not edit the SDF files by hand.
- `tools/check_world.py`: A validation script to ensure the generated world matches the layout spec.
- `worlds/warehouse.sdf`: The generated world file (committed to the repo).
- `models/`: Contains the generated models: walls, shelves (closed sides on the lowest level, so the lidar sees them as solid), the gates that close the pickup and door openings, and visual-only floor markers (pickup, door, parking, charger, keepout).

## 🛠️ How to Regenerate the World
If `layout_spec.yaml` changes, run this from the repository root to update the world:
```bash
python3 ros2_ws/src/warehouse_world/tools/generate_world.py

```

To check that the committed world is up to date with the spec, without writing anything:
```bash
python3 ros2_ws/src/warehouse_world/tools/generate_world.py --check
```

## ✅ How to Validate the World
```bash
python3 ros2_ws/src/warehouse_world/tools/check_world.py
```
It prints `PASS`, or `FAIL` with the list of problems. Walls and shelves are required; the floor markers are optional.

## ▶️ How to Run the World in Gazebo (Harmonic)
The world loads its models through `model://` URIs, so Gazebo must be told where the models are.
Without this the world opens empty. From the repository root:
```bash
export GZ_SIM_RESOURCE_PATH=$PWD/ros2_ws/src/warehouse_world/models:$GZ_SIM_RESOURCE_PATH
gz sim -r ros2_ws/src/warehouse_world/worlds/warehouse.sdf
```

## 🗺️ Map (Task M7)
- `maps/map.yaml` + `maps/map.pgm`: SLAM Toolbox map, 0.05 m per pixel. Zero is the bottom-left corner
  of the grid, so map coordinates equal the layout coordinates.
- `config/slam_mapping.yaml`: SLAM Toolbox's default online async settings with `base_frame: base_link`
  and a new scan is used every 0.2 m / 0.2 rad (the default 0.5 is coarse for one-cell aisles).

### How to make it again
Source the built workspace (`ros2_ws/install/setup.bash`) in every terminal, then run from the repo root.
```bash
# 1. World + robot, default spawn (6.5, 8.5), yaw 0
ros2 launch warehouse_bringup warehouse_sim.launch.py
# 2. SLAM
ros2 launch slam_toolbox online_async_launch.py use_sim_time:=true \
  slam_params_file:=$PWD/ros2_ws/src/warehouse_world/config/slam_mapping.yaml
# 3. Drive one slow loop around the shelves and return to the start
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.3 -p turn:=0.6
# 4. Save
ros2 run nav2_map_server map_saver_cli -f ros2_ws/src/warehouse_world/maps/map \
  --ros-args -p save_map_timeout:=10.0
```
If `ros2 topic type /cmd_vel` prints `TwistStamped`, add `-p stamped:=true` in step 3.

5. SLAM puts zero where the robot started, so add the spawn pose to `origin` in `maps/map.yaml`.
   Use the `x_pose`/`y_pose` you launched with (default 6.5, 8.5); the spawn yaw must be 0,
   otherwise the map is rotated and adding the pose is not enough:
   `[-6.465, -7.542, 0]` + `(6.5, 8.5)` = `[0.035, 0.958, 0]`.
   `origin` is the bottom-left pixel of the image, not the warehouse corner. The image starts at the
   first surface the lidar saw, so it is not exactly zero.
6. Check the map against the layout (must print `PASS`):
```bash
python3 ros2_ws/src/warehouse_world/tools/check_map.py
```

## 📍 Shelf coordinates (Task B6)
- `config/shelf_coords.yaml`: for every shelf its centre and the poses (x, y, yaw) where a robot stands
  to use it, in the `map` frame. Generated from `shared/layout_spec.yaml`; do not edit it by hand.
```bash
python3 ros2_ws/src/warehouse_world/tools/generate_shelf_coords.py           # write
python3 ros2_ws/src/warehouse_world/tools/generate_shelf_coords.py --check   # must print PASS
```
