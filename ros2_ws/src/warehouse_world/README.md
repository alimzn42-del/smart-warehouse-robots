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
