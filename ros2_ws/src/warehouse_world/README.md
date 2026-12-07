# Warehouse World (Task M6)

This package contains the SDF world for the warehouse, generated entirely from `shared/layout_spec.yaml`. 

## 📁 Package Structure
- `tools/generate_world.py`: Reads the spec via `shared/layout/loader.py` and generates the SDF world and models. Do not edit the SDF files by hand.
- `tools/check_world.py`: A validation script to ensure the generated world matches the layout spec.
- `worlds/warehouse.sdf`: The generated world file (committed to the repo).
- `models/`: Contains the generated models (walls, shelves, and visual floor markers).

## 🛠️ How to Regenerate the World
If `layout_spec.yaml` changes, run this from the repository root to update the world:
```bash
python3 ros2_ws/src/warehouse_world/tools/generate_world.py

