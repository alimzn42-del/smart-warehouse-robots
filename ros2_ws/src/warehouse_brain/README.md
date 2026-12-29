# warehouse_brain

Central brain of the warehouse (task M17). It reveals the orders of a scenario, gives every box
to a robot, drives the robots with Nav2 and moves the boxes with the grasp services.

## Run
Build once, and again after every change (also after a new scenario file):
```bash
cd ros2_ws && source /opt/ros/jazzy/setup.bash && colcon build
```
In every terminal first:
```bash
cd ros2_ws && source /opt/ros/jazzy/setup.bash && source install/setup.bash
```

| Terminal | Command |
|---|---|
| 1 | `ros2 launch warehouse_bringup warehouse_system.launch.py` (add `gui:=false` for less load) |
| 2 | `ros2 run warehouse_brain brain_node` |

The brain waits until Nav2 and the grasp node are ready. The run ends with `ALL ORDERS DELIVERED`.
To run it again, restart only the brain (all boxes must have been delivered; otherwise restart both).

Another scenario (format: `shared/data_contract.md`):
```bash
ros2 run warehouse_brain brain_node --ros-args \
  -p scenario:=$(ros2 pkg prefix --share warehouse_brain)/config/scenario_busy.json
```

| Scenario | Content |
|---|---|
| `scenario_small.json` (default) | 2 orders, 3 boxes: 2 stored, 1 direct delivery (D17) |
| `scenario_busy.json` | 6 orders, 9 boxes close together. Order generator, seed 5; its settings are in the file |

## Files
| File | Role | ROS |
|---|---|---|
| `warehouse_state.py` | Orders, boxes, slots, door room, handover. Same rules as the grid env | no |
| `warehouse_grid.py` | Shortest paths and task times, from the layout and `env_v3.yaml` | no |
| `rule_policy.py` | Robot and slot choice, same rules as the grid baseline. B20 replaces it with the model | no |
| `brain_node.py` | Main loop, Nav2 goals, grasp calls, locks | yes |

## Rules
- The brain never blocks: goals and services are asynchronous, the answers come in callbacks.
- One robot at a time at every stop point. The point is locked before the robot goes there and
  opened when the robot has left it. Shelves that share a stop point share the lock.
- Pickup and door are locked only by a robot near them; the others go to a waiting point.
- Point busy: the robot waits and keeps its slot. This is not a failure.
- Goal failed: try again after 5 s. After 3 failures with a box for a shelf: another shelf.
- No answer: the same request is sent again. Grasp node after 5 s; Nav2 when the robot stands still
  for 20 s at its goal or 90 s on the way (once, then the goal counts as failed). This is safe:
  the grasp services answer success when the work is already done, and refuse a repeated request
  that comes after a newer one of the same robot.
- After every goal the brain checks the distance itself: Nav2 can report success for a new goal
  when it replaces another one at the last moment.

## Tests
```bash
cd ros2_ws/src/warehouse_brain && python3 -m pytest test
```
The comparison with the grid baseline needs `gymnasium`; without it, it is skipped.

## Measured (four runs, 2026-12-24 and 2026-12-25 (run 4), `scenario_busy.json`, `gui:=false`)
| Run | All 6 orders delivered after (simulation time) | Order preparation time | Failed goals |
|---|---|---|---|
| 1 | 506 s | 89 to 305 s, mean 184 s | 0 |
| 2 | 577 s | 133 to 332 s, mean 243 s | 0 |
| 3 (shelf locks open at 0.7 m) | 668 s | 261 to 437 s, mean 357 s | 0 |
| 4 (lost answers handled) | 712 s | 174 to 440 s, mean 351 s | 0 |

The same scenario does not give the same times twice (run 3 ran at 0.5 to 0.8 of real time),
so one run is not enough for a comparison.
Run 1: simulation speed about 97% of real time in the second half of the run;
30 to 45% in the first 160 s, while another load was on the PC (cause not known).

All runs in this table were made with Nav2's default path angle limit (1.0 rad). Since B27 it is
0.5 rad (`MAX_PATH_ANGLE` in `warehouse_nav.launch.py`): with 1.0 rad, robots stood up to 50 s
before the door and the pickup. Same scenario, one run each, 2026-12-24:

| PC | Path angle limit | `Failed to make progress` | Longest trip to the pickup | Mean preparation time |
|---|---|---|---|---|
| Baraa | 1.0 rad | 16 | 57 s | 237 s |
| Baraa | 0.5 rad | 0 | 17 s | 144 s |
| Mohammed | 1.0 rad | 7 | 65 s | 217 s |
| Mohammed | 0.5 rad | 1 | 22 s | 174 s |

## Known limits
- A task stays with the robot that got it, as in the grid env. The 305 s of run 1 are mostly one box
  that waited 168 s for its robot.
- The waiting point at cell (2, 6) is next to the stop points of `shelf_1_8` and `shelf_2_8`.
  One storage trip there took 60 s; the cause is not known. It may be the same stop as in B27.
  A lock opens already 0.7 m from
  a shelf stop point: with 1.0 m, a robot at (2, 6) or (2, 3) could keep the lock of the shelf next
  to it and block the robot at the pickup forever. The brain checks these distances when it starts.
  In run 3, robots stopped at (2, 6) 0.92 to 0.97 m from the stop point of `shelf_2_8`.
- The change of shelf after 3 failures has not happened in a Gazebo run yet.
- If a shelf can never be reached and all other slots are taken or reserved, the robot keeps
  trying that shelf and the other robots can end up waiting behind it.
- Taking and leaving a box takes no time in Gazebo, but the policy counts the handling times of
  `env_v3.yaml`. Times from Gazebo and from the grid env cannot be compared directly.
- Robot positions come from Gazebo (`/robotN/true_pose`), not from AMCL.

## Rules or trained model (B20)
```bash
ros2 run warehouse_brain brain_node --ros-args -p policy:=rl     # trained model
ros2 run warehouse_brain brain_node                              # fixed rules (default)
```
- The model is `config/rl_policy.npz`, computed with numpy: ROS needs no torch.
- To make this file again from a `.pt` model, in the AI environment, from the repo root:
  `python -m ai.scripts.export_policy`. It also checks that numpy and torch decide the same.
- If a shelf fails 3 times, the rules choose the new slot, not the model.
- If the model fails, the rules decide until the end of the run and the brain logs an error (M20).
  This covers the start (no file, damaged file, other robots or map) and every decision (an
  exception, or a value that is not a number). The last line of the run says who decided at the end.
- To try it, give a model file that does not exist: `-p policy:=rl -p model:=/tmp/no_model.npz`
