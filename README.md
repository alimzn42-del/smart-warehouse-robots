# Smart Warehouse Robots

## Project overview

A simulated warehouse where 3 TurtleBot4 robots work in Gazebo. Products come from a production line, are stored on shelves, and are later retrieved to a delivery door.

A central brain decides which robot gets each job and which storage slot is used. It uses DQN with a CNN Q-network trained in a grid environment. The robots have batteries and need to charge.

The project is simulation only.

## Team

- Mohammed
- Baraa
- Ahmad

The task split is in the project plan (MASTER), not here.

## Repository structure

```text
smart-warehouse-robots/
├── README.md                    This file
├── .gitignore                   Files Git must not track
├── ros2_ws/                     ROS 2 workspace
│   └── src/                     ROS 2 packages
│       ├── warehouse_interfaces/  Custom messages and services
│       ├── warehouse_world/       World data
│       │   ├── worlds/            Gazebo worlds
│       │   ├── models/            Gazebo models
│       │   ├── maps/              Maps
│       │   └── config/            Shelf coordinates, keepout mask
│       ├── warehouse_bringup/     Bringup package
│       │   ├── launch/            Launch files
│       │   └── config/            Nav2 params per robot
│       ├── warehouse_brain/       Central brain node
│       ├── warehouse_grasp/       Attach/detach and robot status
│       └── warehouse_battery/     Battery and charging node
├── ai/                          AI code
│   ├── envs/                    Grid environment, battery inside env, render
│   ├── agents/                  DQN (CNN Q-network, replay buffer, target net, training) and rule baseline; same interface
│   ├── evaluation/              Metrics, training curves, Q-value heat map, RL vs baseline
│   ├── configs/                 One config file per training run
│   ├── tests/                   Sanity checks for the env
│   ├── models/                  Final trained model only (tracked)
│   └── outputs/                 Checkpoints, logs, plots (ignored)
├── shared/                      Files read by both ROS and AI: layout_spec.yaml (M3), data_contract.md (B3), robot params incl. battery numbers (separate file), order generator (A4)
├── scripts/                     Helper scripts (not ROS packages)
│   └── sim/                     TurtleBot 4 depot sim: staggered start, TF rate check
└── docs/                        Report, presentation, video, extra docs
```

Some of these files do not exist yet. They are added by their own tasks.

## Requirements

- Ubuntu 24.04 (native or WSL2)
- ROS 2 Jazzy
- Gazebo Harmonic
- Nav2
- TurtleBot4 simulation packages
- Python (AI dependencies: TODO)

## Setup

```bash
git clone https://github.com/alimzn42-del/smart-warehouse-robots.git
cd smart-warehouse-robots/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build
source install/setup.bash
```

## Troubleshooting

### `No module named 'catkin_pkg'`

If the build fails with this error, CMake picked a non-system Python. The most common cause is an active venv, conda, or uv environment in the same terminal.

**Rule:** never build `ros2_ws` with the AI Python environment active.

First, check which Python the terminal uses:

```bash
which python3
```

It must print `/usr/bin/python3`. If it does not and an environment is active, deactivate it, delete `build/`, `install/`, and `log/` in `ros2_ws`, and build again.

If no environment is active and the build still fails, even if `which python3` prints `/usr/bin/python3`, CMake may have found another installed Python (e.g. one installed by uv in `~/.local/bin`). Pass the system Python each time you build:

```bash
colcon build --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
```

This only affects this workspace (the setting is saved in its `build/` folder), not other colcon workspaces on your machine. If you delete `build/`, you need the option again.

If it still fails, delete `build/`, `install/`, and `log/` in `ros2_ws` and run the same command again.

### TurtleBot 4 sim never reaches "Navigation: active" (WSL)

Starting the whole sim, localization and Nav2 in one launch can block on a lost service reply (no map in RViz, no `odom -> base_link`). Start it in stages instead:

```bash
scripts/sim/start_tb4_depot_sim.sh
```

Cause, manual steps and clean-up: [docs/tasks/M2_tb4_sim_fix_notes.md](docs/tasks/M2_tb4_sim_fix_notes.md).

## Running

TODO

## Workflow rules

- Never push to `main`.
- One branch per task: `<TaskID>-<short-name>`, e.g. `M4-repo-structure`. Commit messages start with the task ID.
- Open a PR when the task's "Done when" items are met.
- Reviewer = the person who owns the review task for it in the plan. He runs it on his machine, checks each "Done when" item, and writes problems as PR comments.
- The owner fixes on the same branch.
- Mohammed merges every approved PR. If an approved PR is not merged within 48 h, Baraa merges it.
- If a merge conflict is in someone else's code, the PR goes back to its owner to resolve on his branch.
- The repo is public: never commit passwords, tokens, or keys.
- The final trained model goes in `ai/models/` (GitHub limit: 100 MB per file). Everything else generated goes in `ai/outputs/` and is not committed.

## Results

TODO (RL vs rule baseline)
