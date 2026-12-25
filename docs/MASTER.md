# Smart Warehouse Robots (ROS 2 + Neural Networks) - MASTER
Version: v2.9 | Date: 2026-12-24 (v2.9: M17, B18, B19, B20, M18, M21 done and merged; new B27 + M27, Nav2 stops before the stations; D27-D29 confirmed; D30, D31. v2.8: M8 and M12 done, B6 and B11 merged; B18 part 1 merged; M17 done, in review; D27-D29; phase 5 started. v2.7: B7 done, M7 merged; B6 and B11 done, in review; D25, D26; phase 4 status. v2.6: ROS delivery moved to 2026-12-30; D6 outcome recorded; D22-D24; phase 4 status. v2.0-v2.4: RL delivery moved to 2026-12-17 and RL tasks put first, D18-D21, phase 1 closed. v2.5: phases 2 and 3 closed, all RL tasks done and merged; phase 4 current)

## Goal
University project merging two courses (ROS 2, Neural Networks lab). A simulated warehouse with 3 robots: products arrive at the end of a production line, robots store them on shelves, and later retrieve a customer's order to the delivery door. A central brain decides (1) which robot takes each task and (2) which shelf slot each product goes to. These two decisions are learned with Deep RL (DQN with a CNN Q-network) in a simplified grid environment, then plugged into the ROS system. Robots have batteries and must charge. Simulation only; no hardware delivery.

Finished = full run in Gazebo (3 robots, store + retrieve + charge, keepout zones) driven by the trained model, plus numbers showing RL vs. rule-based baseline, report, presentation, README.

Deadlines:
- RL part (Neural Networks course): 2026-12-17. A working demo: trained DQN-CNN running in the grid env next to the rule baseline, with RL vs baseline numbers. No discussion or slides required.
- Full project (ROS 2 course): 2026-12-30 (moved from 2026-12-23, D22).
No fixed days per phase or task: when one is done, start the next immediately.

## Team
Mohammed (M), Baraa (B), Ahmad (A). Ahmad is not in this Project; he works from a separate brief file.
- M + B work as a pair. Each slice has a lead and an assistant; roles swap every slice.
- A works alone on important slices that nothing else waits for. Each has a stub (used if late) and a backup owner.

## How tasks work
- Every task has an ID (M5, B11, A4). Open a chat in this Project and write the ID. One chat = one task.
- In that chat Claude: finds the task below, checks that its "Depends on" tasks are done (asks the user), flags missing prerequisite knowledge, then works on it.
- Lead task = the core build and the logic decisions of the slice.
- Assist task = a real piece of the same slice, built by the assistant.
- Review task = run the other person's work on your own machine, check its "Done when" items one by one, read the code, list problems. Problems go back to the owner, who reopens his task ID to fix them.
- If the assistant needs a decision or is stuck, he asks the lead. Inside a slice, the lead decides the logic.
- Status in the group for every task: started, halfway, done. No update for 48 h, or a task still open when the rest of the phase is done: the backup takes it over. Applies to everyone.
- A phase closes when all its tasks, including reviews, are done.

## Phases
| # | Phase | Goal | Status |
|---|-------|------|--------|
| 1 | Foundations & contracts | RL basics, layout + data format + repo agreed | done (2026-12-10) |
| 2 | RL env | Grid env v1 (1 robot) then v2 (3 robots, battery); rule baseline; metrics | done (2026-12-13) |
| 3 | RL brain & RL delivery | Trained DQN-CNN; RL vs baseline numbers; working RL demo 2026-12-17 | done (2026-12-13) |
| 4 | ROS version 1 & scale up | Our world + map in Gazebo; 3 robots | current (only M11 and B12 open) |
| 5 | ROS brain & integration | Central brain node; battery + keepout in ROS; model drives the ROS system | current together with phase 4 (brain, grasp, status topics and RL policy merged; open: A6, A7, M20, B27, M22) |
| 6 | Delivery | Report, presentation, README, video (2026-12-30) | todo |

Fallback: if 3 robots are not stable in Gazebo by the end of phase 4, Gazebo runs with 2 robots; the grid env stays at 3.

## Task list

### Phase 1 - Foundations & contracts
| ID | Task | Depends on | Done when |
|---|---|---|---|
| M1 | RL foundations: MDP -> Bellman -> Q-learning -> DQN (replay buffer, target network), from the math | - | Tabular Q-learning toy grid script runs; Q-update explained in own words; equations recorded |
| M3 | Lead: `layout_spec.yaml` (grid size, sections, shelves/slots, pickup, delivery door, charging, parking, keepout) | - | File committed and reviewed (B4) |
| M4 | Lead: Git repo + folder structure + README skeleton | - | All three cloned it |
| M5 | Review B3 | B3 | Review notes sent; fixes done |
| B1 | RL foundations (same as M1) | - | Same as M1 |
| B2 | WSL back to 2.6.3 (GPU); depot sim + robot to a `Nav2 Goal`; concepts Gazebo, RViz, TF, AMCL, Nav2 | - | Robot reached a goal on his machine with GPU rendering |
| B3 | Lead: `data_contract.md` (product and order fields: id, colour, customer, order id, pickup time...) in the graduation-line format | - | File committed and reviewed (M5, A3) |
| B4 | Review M3 + M4 | M3, M4 | Review notes sent; fixes done |
| A1 | Environment setup + depot sim + robot to a `Nav2 Goal` | - | Robot reached a goal on his machine |
| A2 | RL foundations (same as M1) | - | Same as M1 |
| A3 | Review B3 from the order-generator side | B3 | Comments sent |

### Phase 2 - RL env
| ID | Task | Depends on | Done when |
|---|---|---|---|
| B8 | Lead grid env v1: Gymnasium API (`reset`/`step`), 1 robot, store + retrieve, reads `layout_spec.yaml`, order-generator interface | M3, B3 | Env runs full episodes |
| M9 | Assist env: render function (env state during an episode: robots, boxes, battery; may build on the M3 layout renderer, D21); sanity script (random policy, many episodes, invariants: no product on two slots, no robot in a wall) | B8 | Script passes |
| M10 | Review B8 | B8 | Review notes sent; fixes done |
| B9 | Review M9 | M9 | Review notes sent; fixes done |
| A4 | Order generator: products + orders in `data_contract.md` format, calm and peak periods | B3 | Generator output validated against the contract |
| B10 | Review A4 and plug it into env v1 (backup owner of A4). Plug-in done inside M13 (env v2 reads A4's generator); left: run check on his machine | A4, B8 | Env runs with A4's generator |
| M13 | Lead grid env v2: 3 robots, actions = robot assignment + slot, multi-channel grid state | B8 | Env runs full episodes with 3 robots |
| B13 | Assist: rule baseline (nearest free robot, nearest free slot) + metrics logger (storage time, order prep time, distance, waits/collisions, backlog) | M13 | Baseline runs; metrics CSV produced |
| B14 | Review M13 | M13 | Review notes sent; fixes done |
| M14 | Review B13 | B13 | Review notes sent; fixes done |
| A5 | Battery + charging in grid env (battery drain per move, charging station, battery channel in state) | M13 | Env runs with battery; robots charge |
| B15 | Review A5 and merge it (backup owner of A5) | A5 | Merged; env v2 runs with battery |

### Phase 3 - RL brain & RL delivery (due 2026-12-17)
| ID | Task | Depends on | Done when |
|---|---|---|---|
| B16 | Lead: DQN with CNN Q-network (fully convolutional, one Q-value per cell), replay buffer, target network; train on env v2. First decide: charging by RL or by rule | M13, B13 (A5/B15 if ready) | Trained model saved; learning curve rises and flattens |
| M15 | Assist: training curves, heat map of Q-values over the warehouse, checkpoint save/load, run config files | B16 | Heat map image + curves committed |
| M16 | Review B16 | B16 | Review notes sent; fixes done |
| B17 | Review M15 | M15 | Review notes sent; fixes done |
| A8 | Evaluation: RL vs baseline in grid env, calm + peak, several seeds; table + plots. On the critical path for 2026-12-17 | B16, B13 | Results table + plots committed |
| B23 | Review A8 (backup owner of A8) | A8 | Review notes sent; fixes done |
| M26 | Lead: RL demo for the Neural Networks course: one command loads the trained model, runs it in the grid env with render next to the rule baseline, prints the RL vs baseline metrics | B16, A8 | Demo runs end to end; ready by 2026-12-17 |
| B26 | Assist: run the demo on his own machine from a clean clone; list and fix what breaks | M26 | Demo runs on his machine without manual fixes |

### Phase 4 - ROS version 1 & scale up
| ID | Task | Depends on | Done when |
|---|---|---|---|
| M2 | Finish Nav2 concepts 4-5 (`odom` frame, who publishes `odom -> base_link`, Nav2 black box) | - | Labeled `rqt_graph` of the running depot sim |
| M6 | Lead world (done by A, D20): SDF world of our warehouse (walls, shelves, aisles) from `layout_spec.yaml` | M3, M4 | World opens in Gazebo, matches the spec |
| B5 | Assist world: charging station, delivery door, parking spots; launch file that starts our world + 1 TB4 | M6 | One command starts world + robot |
| M7 | Lead map: `SLAM Toolbox` map, zero at a warehouse corner | M6, B5 | `map.yaml` + image committed; all coordinates positive |
| B6 | Assist map: `shelf_coords.yaml` (slot coordinates in `map` frame); navigate to 3 goals on the new map | M7 | File committed; 3 goals reached |
| B7 | Review M6 + M7 | M6, M7 | Review notes sent; fixes done |
| M8 | Review B5 + B6 | B5, B6 | Review notes sent; fixes done |
| B11 | Lead: 3 TB4 robots with `namespaces`, one TF tree per robot, same map file and same zero for all (D24) | M7, B5, B2 | 3 robots reach separate goals at the same time |
| M11 | Assist: spawn poses at parking spots, launch arg for robot count; TF check (each robot has its own `map -> odom -> base_link` in `/robotN/tf`, and all use the same map and zero, D24); CPU/RAM for 1, 2, 3 robots headless | B11 | Measurements table committed |
| M12 | Review B11 | B11 | Review notes sent; fixes done |
| B12 | Review M11 | M11 | Review notes sent; fixes done |

### Phase 5 - ROS brain & integration
| ID | Task | Depends on | Done when |
|---|---|---|---|
| M17 | Lead: central brain ROS 2 Python node: task queue, rule policy, Nav2 goals to 3 robots with `ActionClient` (D27), order intake | B11, M13 | Products stored and orders retrieved in Gazebo by rules |
| B18 | Assist: part 1 software grasp (attach/detach); part 2 robot status/task topics, published by the brain (needed by A6) | part 2: M17 | Product follows robot and drops at the slot |
| B19 | Review M17 | M17 | Review notes sent; fixes done |
| M18 | Review B18 | B18 | Review notes sent; fixes done |
| A6 | Battery + charging in ROS: battery counter, go-to-charge behaviour (fixed rule, D6) | M17 | Robot charges in Gazebo |
| A7 | Keepout zones: filter mask + `Keepout Filter` config | M7, B11 | Paths avoid the zones |
| M19 | Review A6 + A7 (backup owner of both) | A6, A7 | Merged |
| B20 | Lead: trained model inside central brain; policy switch rules/RL by parameter | B16, M17 | Gazebo run driven by RL decisions |
| M20 | Assist: fallback to rules if the model fails (the ROS state -> grid tensor conversion was done in B20, `rl_policy.py`) | B20 | Fallback tested |
| M21 | Review B20 | B20 | Review notes sent; fixes done |
| B21 | Review M20 | M20 | Review notes sent; fixes done |
| B27 | Robots stand still for about 50 s before the door and the pickup: find the cause and fix it (added 2026-12-24) | M17 | Same scenario runs without `Failed to make progress` |
| M27 | Review B27 | B27 | Review notes sent; fixes done |
| M22 | Lead: full Gazebo run: store, retrieve, charge, keepout, 3 robots, RL policy. The brain timeout for lost answers must be in before (see M17 follow-ups) | B20, A6, A7 | Full run completes without manual help |
| B22 | Assist: scenario script, screen recording, full run on his machine | M22 | Recording saved |

### Phase 6 - Delivery (due 2026-12-30)
| ID | Task | Depends on | Done when |
|---|---|---|---|
| B24 | Lead: report structure and final merge (reuses A8 results and the RL demo) | all phase 5 | Report complete |
| M23 | Assist: report sections for own slices; full review of the report | B24 | Sections in; review done |
| M24 | Lead: presentation | all phase 5 | Slides complete |
| B25 | Assist: slides for own slices; demo video edit | M24, B22 | Video + slides done |
| A9 | README (install, run, reproduce) + results section of the report | A8, M22 | README works on a clean clone |
| M25 | Review A9 (backup owner of A9) | A9 | README tested |

## Current phase: 4 - ROS version 1 & scale up (phase 5 runs in parallel)
- Goal: our world + map in Gazebo; 3 robots navigate in it at the same time. Then the brain drives them.
- Phase 4 closes when M11 and B12 are done. Everything else in it is done and merged: M2, M6, B5, M7, B7, B6 (PR #26), B11 (PR #27), M8, M12.
- Phase 5 so far (all 2026-12-24 unless noted):
  - B18: part 1 (software grasp) merged 2026-12-22, PR #28. Part 2 (status topics) merged, PR #30, reviewed in M18.
  - M17 (central brain): merged, PR #29. B19 found a deadlock between a waiting point and a shelf; fixed by opening shelf locks at 0.7 m (D28).
  - B20 (trained model in the brain): merged, PR #31, reviewed in M21. `policy:=rl` or `policy:=rule` (default).
  - B27 (stops before the stations): fixed and tested, branch `B27-door-traffic`, waits for M27.
- Next, per person:
  - Baraa: report (B24) from 2026-12-25, the sections that are ready: RL training and results, world and map, robots, brain. Then B12 and B21 when M11 and M20 are ready.
  - Mohammed: M27, M11, timeout for lost answers (M17 follow-ups), M20.
  - Ahmad: A7 (nothing blocks it) and A6 (M17 and the status topics are merged). No branch of either on GitHub on 2026-12-24.
- Chain to watch: A6 + A7 -> M22 -> B22 (video) -> B25. This is the biggest risk for 2026-12-30.
- Inputs:
  - One command for the whole simulation (Gazebo, 3 robots, grasp, Nav2): `ros2 launch warehouse_bringup warehouse_system.launch.py` (`gui:=false` = no Gazebo window). Then `ros2 run warehouse_brain brain_node` (rules) or with `--ros-args -p policy:=rl` (trained model).
  - `warehouse_brain/README.md`: how to run, rules, scenarios (`scenario_small.json`, `scenario_busy.json`), measurements, known limits.
  - `warehouse_world/config/shelf_coords.yaml` (goal poses), `warehouse_bringup/config/robots.yaml` (names, start poses), `shared/layout_spec.yaml` + loader, `ros2_ws/src/warehouse_world/maps/map.yaml` (map coordinates = Gazebo coordinates = layout coordinates).
- M17 results (2026-12-24, MohammedPC, `gui:=false`, simulation time, no failed goal):
  - Small scenario (2 orders, 3 boxes): 307.5 s.
  - Busy scenario (6 orders, 9 boxes): 506 s and 577 s. The same scenario does not give the same times twice, so one run is not enough for a comparison.
- Notes for A6: `/warehouse/robots` and `/warehouse/boxes` (types in `warehouse_interfaces/msg`) are published once per second. A robot is free when `tasks == 0`; do not use `status` for this, a robot can be `parking` with a task. The RL policy gets battery 100% until A6 is ready (`BATTERY` in `rl_policy.py`).
- Gazebo results on BaraaPC (2026-12-24, simulation time, no failed goal in any run, one run each):
  | Scenario | Policy | Lock 0.7 m | Path angle limit (B27) | All orders after | Mean preparation |
  |---|---|---|---|---|---|
  | small, window open | rule | no | 1.0 rad | 348 s | - |
  | small, window open | rl | yes | 1.0 rad | 320.5 s | 68 s |
  | small | rule | yes | 1.0 rad | 314.5 s | 70 s |
  | busy | rl | yes | 1.0 rad | 645 s | 302 s |
  | busy | rl | yes | 1.0 rad | 585 s | 237 s |
  | busy | rl | yes | 0.5 rad | 463.5 s | 144 s |
  - Not measured yet: busy scenario with the rules and 0.5 rad. RL and rules must not be compared from this table.
- RL vs rules in a simplified simulator of the brain (not Gazebo), mean preparation time, rules / model: busy scenario 131 / 134 s (20 runs), 40 similar days 125 / 126 s, 40 high-load days 115 / 113 s. All days finished. Same result as A8: the model is as good as the rules, not better.
- M17 follow-ups (M, before M22):
  - Timeout when an answer of Nav2 or of the grasp node is lost. Without it that robot stops for the rest of the run; lost answers already happened on WSL (`docs/tasks/M2_tb4_sim_fix_notes.md`).
  - Only noted, no work planned: a shelf that can never be reached while all other slots are taken stalls the run; the change of shelf after 3 failures has not happened in a Gazebo run yet; one 45 s stop at `shelf_1_8` where the robot already faced the shelf (B27, cause not known, did not come back).
- Notes for M11:
  - Start poses at the parking spots are already in `robots.yaml` (B11). Left: launch arg for the robot count, TF check, measurements for 1, 2, 3 robots.
  - BaraaPC, 2026-12-21, 3 robots without Nav2: lidar about 8.4 Hz instead of 10, so about 85% of real time.
  - BaraaPC, 2026-12-24, full system with the brain: small scenario with the window 54 to 55% of real time, busy scenario without the window about 58 to 60%.
  - BaraaPC, 2026-12-22, 3 robots with Nav2, Gazebo window open, no RViz: load average 23.7 on 16 threads while two robots drive; RAM 3.8 of 11 GB after start.
  - MohammedPC, 2026-12-24, 3 robots with Nav2, WSL limit 10 GB: small scenario with the window about 90% of real time. Busy scenario without the window about 97%, but 30-45% in the first 160 s while the robots were mostly idle: another load on the PC, not identified.
  - MohammedPC, 2026-12-24: WSL crashed during a busy run with the Gazebo window and Docker Desktop open; speed had dropped to about 30% before. No out-of-memory message found, cause not confirmed. Until it is known: close Docker, use `gui:=false`. It matters for the video (B22), which needs the window.
  - Write CPU and RAM to a file during the runs, so a crash leaves data.
- Open questions (Mohammed decides):
  - The pickup cell has a floor marker and a closing gate only, no pickup station object. Is that enough? Suggestion: yes, same reasons as D25.
  - D25 and D26 were to be confirmed in M8. M8 is done; confirm that both are accepted.
- Repo housekeeping: `docs/MASTER.md` is still v1.1 and `CLAUDE.md` still has the old deadline (2026-12-23) and the old D6 text. PR reviews use both files: update them in one small PR.

Gaps (flag again when the task starts):
- Phase 5: costmap filters (A7). ROS 2 nodes, topics and callbacks: check with Ahmad before A6.

## Final decisions
- D1: Simulation only; no hardware delivery.
- D2: Motion, obstacle avoidance and keepout use Nav2, not RL.
- D3: RL decides robot assignment and storage slot only; trained outside Gazebo in a grid env.
- D4: Retrieval added; storage decisions are judged by retrieval results.
- D5: Q-network is a CNN over the grid as a multi-channel image (occupancy, robots, customer, battery). Reasons: weight sharing, works on a changed layout (fully convolutional), heat map explains decisions.
- D6: Battery + charging added; battery is a software counter. Charging is decided by a fixed rule, not RL (decided in B16, 2026-12-11).
- D7: Order generator has calm and peak periods.
- D8: Storage factors (customer grouping, pickup time, access, limited good slots, congestion) are state information measured by the reward, never hard-coded rules.
- D9: One comparison only: RL vs rule baseline.
- D10: Product data uses the graduation-line format; simulation generates fake orders. Real MQTT link optional at the end.
- D11: Software grasp, no arm.
- D12: 3 robots.
- D13: Our code understood from inside; Nav2 nodes as black boxes with exact inputs, outputs, topics, key params.
- D14: Do not press `Startup` in this launch setup; wait for `Navigation: active`. Never reset Gazebo while navigation runs.
- D15: Scope frozen until the project is finished.
- D16: M+B pair with swapping lead/assistant; A has non-blocking slices with stubs and backups; task IDs; 48 h status rule.
- D17: Direct delivery to a waiting customer (2026-12-01, agreed by M, B and A). When a box's `box_arrived` event is processed and its customer's `customer_arrived` is earlier in the event list, the box goes straight to the door; otherwise it is stored on a shelf. Fixed rule, not a policy choice: RL still decides only robot and slot (D3). The route never changes later. No box goes to the door before its customer arrives. Same rule for RL and baseline, grid env and ROS brain. Affects B8/M13 (env), B13 (metrics), M17 (central brain). Details: `shared/data_contract.md`, section 8.
- D18: RL delivery moved to 2026-12-17 by the university (2026-12-06). All RL tasks (grid env, baseline, battery in env, DQN-CNN, evaluation, RL demo) come before ROS tasks. Full deadline 2026-12-23 unchanged at that time (moved later, D22). A8 is now on the critical path (backup: B). The university asks for a working RL project, not a discussion or slides.
- D19: M2 moved from phase 1 to phase 4 (2026-12-06): it blocks no RL task.
- D20: Ahmad builds M6 (SDF world) now, in parallel with the RL work of M + B (2026-12-06), so the ROS track is not squeezed into the last 6 days. Task ID stays M6; Mohammed stays its backup.
- D21: PR #9 merged as one piece (2026-12-06): the shared layout loader, checker, renderer and `estimate_peaks` are part of M3. Every consumer reads the layout through the loader. The M3 renderer draws only the static layout; the env render function stays in M9.
- D22: ROS 2 delivery moved from 2026-12-23 to 2026-12-30 (2026-12-20).
- D23: Our launch files build on `nav2_minimal_tb4_sim`, not on `turtlebot4_gz_bringup`: too many processes for 3 robots on WSL. The TB4 camera is removed from our robot description to limit Gazebo memory (2026-12-21, agreed by M and B).
- D24: Multi-robot TF (2026-12-22, agreed by M and B): one namespace and one TF tree per robot (`/robotN/tf`) with the same frame names (`map`, `odom`, `base_link`). All robots load the same map with the same zero, so coordinates are shared. Reason: Nav2 supports this with namespaces; one common tree would need renamed frames in every robot description and Nav2 config. Consequence: a robot does not see the others in TF; the central brain reads each robot's position separately. Replaces "one shared `map` frame" in B11 and M11.
- D25: Stations (chargers, delivery door, parking) stay floor markers in Gazebo, not physical objects (B5, 2026-12-21; decided by B, M confirms in M8). Reasons: the battery is a software counter (D6), and a physical object would be an obstacle on the cell where the robot must stop. The red keepout marker is only visual; the Keepout Filter (A7) keeps robots out.
- D26: Nav2 settings (B6 + B11, 2026-12-22; decided by B, M confirms in M8): Nav2's default `nav2_params.yaml` is read at launch and only our changes are applied in `warehouse_nav.launch.py`; no copied params file. Changes: yaw goal tolerance 0.1 rad (0.25), AMCL update after 0.1 m / 0.1 rad (0.25 / 0.2), 180 beams (60), start pose = spawn pose. Measured at one goal, one run each: true heading error 15 -> 4 deg, AMCL error 12 -> 3 cm. Position tolerance stays 0.25 m, enough for the software grasp (D11).
- D27: The brain talks to the robots with a direct `ActionClient` (`/robotN/navigate_to_pose`) and callbacks, not with Nav2 Simple Commander (M17, 2026-12-24, decided by M, confirmed by B in B19). Reason: Simple Commander has to be asked again and again if the goal is finished, and it blocks while a goal is accepted; with 3 robots the brain must never block.
- D28: Traffic rules of the brain (M17, 2026-12-24, decided by M, confirmed by B in B19). One lock per stop point (not per shelf: some shelves share a stop point); it opens only when the robot has left the point: 0.7 m for a shelf (1.0 m gave a deadlock with the waiting points, B19), 1.5 m for the pickup and the door. Point busy = wait and keep the slot, never a failure. Goal failed = try again, another shelf after 3 failures. The pickup and the door are locked only by a robot near them; the others go to a waiting point.
- D29: Taking and leaving a box takes no time in Gazebo; the 10 / 20 s handling times stay only in the grid env and in the policy's estimates (2026-12-24, decided by M, confirmed by B in B19). Reason: RL vs baseline is compared in the grid env only (D9). Consequence: Gazebo times and grid times are not compared directly; the report says so.
- D30: The trained model runs in ROS with numpy, without torch (B20, 2026-12-24, decided by B, checked by M in M21). `ai/scripts/export_policy.py` writes the weights of `b16_g_a99s0_best.pt` to `warehouse_brain/config/rl_policy.npz` and checks that numpy and torch take the same action (124 of 124 decisions). Reason: the system Python of ROS has no torch, and numpy works on every machine without an extra install. The brain stops at the start if the robots, the map or the slots are not the ones of the training. After 3 failures at a shelf the rules choose the new slot, not the model: this case did not exist in training.
- D31: Nav2 `PathAngleCritic` `max_angle_to_furthest` 0.5 rad instead of 1.0 (B27, 2026-12-24, decided by B, M confirms in M27). Reason: below this angle the robot does not turn towards its path; with 1.0 rad (57 deg) robots stood up to 50 s about 1 m before the door and the pickup, about 50 deg off. Busy scenario, one run each: `Failed to make progress` 16 -> 0, longest trip to the door 59 -> 18 s. The first idea (two robots block each other, station lock opens too early) was wrong; recorded positions showed the robot alone. Belongs to the Nav2 settings of D26.

## Completed phases
- Phase 2 - RL env (closed 2026-12-13): grid env v1 (B8) and v2 with 3 robots reading A4's generator (M13, B10); battery + charging in the env (A5); render + sanity script (M9); rule baseline + metrics logger (B13). All reviewed and merged.
- Key result: one env for training, baseline and evaluation, driven by the real order generator.
- Phase 3 - RL brain & RL delivery (closed 2026-12-13): DQN with fully convolutional CNN Q-network trained on env v2 (B16); curves, Q-value heat map, checkpoints (M15); RL vs baseline evaluation (A8); one-command RL demo (M26), tested from a clean clone (B26). All reviewed and merged.
- Key result: RL demo ready before the 2026-12-17 delivery; numbers in A8's results table.
- Phase 1 - Foundations & contracts (closed 2026-12-10): RL foundations (M1, B1, A2); repo + CLAUDE.md (M4); `layout_spec.yaml` v1.1 with shared loader, checker, renderer (M3, D21); `data_contract.md` v0.4 + D17 (B3); Nav2 goal reached on B and A machines (B2, A1). M2 moved to phase 4 (D19).
- Key result: shared contracts agreed and merged; A4 order generator finished ahead of plan.
- Old plan 1-2: environment set up (WSL2, ROS 2 Jazzy, Gazebo Harmonic, Nav2, TB4 sim) on Mohammed's machine; one robot navigated to a goal (2026-11-08). Concepts Gazebo, RViz, TF solid for Mohammed.
