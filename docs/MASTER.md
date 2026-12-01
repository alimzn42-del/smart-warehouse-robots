# Smart Warehouse Robots (ROS 2 + Neural Networks) - MASTER
Version: v1.1 | Date: 2026-12-01 (v1.1: D17 added, agreed by all three members)

## Goal
University project merging two courses (ROS 2, Neural Networks lab). A simulated warehouse with 3 robots: products arrive at the end of a production line, robots store them on shelves, and later retrieve a customer's order to the delivery door. A central brain decides (1) which robot takes each task and (2) which shelf slot each product goes to. These two decisions are learned with Deep RL (DQN with a CNN Q-network) in a simplified grid environment, then plugged into the ROS system. Robots have batteries and must charge. Simulation only; no hardware delivery.

Finished = full run in Gazebo (3 robots, store + retrieve + charge, keepout zones) driven by the trained model, plus numbers showing RL vs. rule-based baseline, report, presentation, README.

Deadline: 2026-12-23. About 17 working days at ~6 h/day. No fixed days per phase or task: when one is done, start the next immediately.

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
| 1 | Foundations & contracts | RL basics, Nav2 concepts, layout + data format + repo agreed | current |
| 2 | Version 1 | Our world + map in Gazebo; grid env with 1 robot, store + retrieve | todo |
| 3 | Scale up | 3 robots in Gazebo; grid env with 3 robots, battery, baseline, metrics | todo |
| 4 | Brains | Trained DQN-CNN model; central brain ROS node; battery + keepout in ROS | todo |
| 5 | Integration & evaluation | Model drives the ROS system; RL vs baseline numbers | todo |
| 6 | Delivery | Report, presentation, README, video | todo |

Fallback: if 3 robots are not stable in Gazebo by the end of phase 3, Gazebo runs with 2 robots; the grid env stays at 3.

## Task list

### Phase 1 - Foundations & contracts
| ID | Task | Depends on | Done when |
|---|---|---|---|
| M1 | RL foundations: MDP -> Bellman -> Q-learning -> DQN (replay buffer, target network), from the math | - | Tabular Q-learning toy grid script runs; Q-update explained in own words; equations recorded |
| M2 | Finish Nav2 concepts 4-5 (`odom` frame, who publishes `odom -> base_link`, Nav2 black box) | - | Labeled `rqt_graph` of the running depot sim |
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

### Phase 2 - Version 1
| ID | Task | Depends on | Done when |
|---|---|---|---|
| M6 | Lead world: SDF world of our warehouse (walls, shelves, aisles) from `layout_spec.yaml` | M3, M4 | World opens in Gazebo, matches the spec |
| B5 | Assist world: charging station, delivery door, parking spots; launch file that starts our world + 1 TB4 | M6 | One command starts world + robot |
| M7 | Lead map: `SLAM Toolbox` map, zero at a warehouse corner | M6, B5 | `map.yaml` + image committed; all coordinates positive |
| B6 | Assist map: `shelf_coords.yaml` (slot coordinates in `map` frame); navigate to 3 goals on the new map | M7 | File committed; 3 goals reached |
| B7 | Review M6 + M7 | M6, M7 | Review notes sent; fixes done |
| M8 | Review B5 + B6 | B5, B6 | Review notes sent; fixes done |
| B8 | Lead grid env v1: Gymnasium API (`reset`/`step`), 1 robot, store + retrieve, reads `layout_spec.yaml`, order-generator interface (stub until A4) | M3, B3 | Env runs full episodes |
| M9 | Assist env: render function; sanity script (random policy, many episodes, invariants: no product on two slots, no robot in a wall) | B8 | Script passes |
| M10 | Review B8 | B8 | Review notes sent; fixes done |
| B9 | Review M9 | M9 | Review notes sent; fixes done |
| A4 | Order generator: products + orders in `data_contract.md` format, calm and peak periods | B3 | Generator output validated against the contract |
| B10 | Review A4 and plug it into env v1 (backup owner of A4) | A4, B8 | Env runs with A4's generator |

### Phase 3 - Scale up
| ID | Task | Depends on | Done when |
|---|---|---|---|
| B11 | Lead: 3 TB4 robots with `namespaces`, one shared `map` frame and zero | M7, B5, B2 | 3 robots reach separate goals at the same time |
| M11 | Assist: spawn poses at parking spots, launch arg for robot count; TF check (one `map`); CPU/RAM for 1, 2, 3 robots headless | B11 | Measurements table committed |
| M12 | Review B11 | B11 | Review notes sent; fixes done |
| B12 | Review M11 | M11 | Review notes sent; fixes done |
| M13 | Lead grid env v2: 3 robots, actions = robot assignment + slot, multi-channel grid state | B8 | Env runs full episodes with 3 robots |
| B13 | Assist: rule baseline (nearest free robot, nearest free slot) + metrics logger (storage time, order prep time, distance, waits/collisions, backlog) | M13 | Baseline runs; metrics CSV produced |
| B14 | Review M13 | M13 | Review notes sent; fixes done |
| M14 | Review B13 | B13 | Review notes sent; fixes done |
| A5 | Battery + charging in grid env (battery drain per move, charging station, battery channel in state) | M13 | Env runs with battery; robots charge |
| B15 | Review A5 and merge it (backup owner of A5) | A5 | Merged; env v2 runs with battery |

### Phase 4 - Brains
| ID | Task | Depends on | Done when |
|---|---|---|---|
| B16 | Lead: DQN with CNN Q-network (fully convolutional, one Q-value per cell), replay buffer, target network; train on env v2. First decide: charging by RL or by rule | M13, B13 (A5/B15 if ready) | Trained model saved; learning curve rises and flattens |
| M15 | Assist: training curves, heat map of Q-values over the warehouse, checkpoint save/load, run config files | B16 | Heat map image + curves committed |
| M16 | Review B16 | B16 | Review notes sent; fixes done |
| B17 | Review M15 | M15 | Review notes sent; fixes done |
| M17 | Lead: central brain ROS 2 Python node: task queue, rule policy, `Nav2 Simple Commander` to 3 robots, order intake | B11, M13 | Products stored and orders retrieved in Gazebo by rules |
| B18 | Assist: software grasp (attach/detach) + robot status/task topics | M17 | Product follows robot and drops at the slot |
| B19 | Review M17 | M17 | Review notes sent; fixes done |
| M18 | Review B18 | B18 | Review notes sent; fixes done |
| A6 | Battery + charging in ROS: battery counter, go-to-charge behaviour | M17 | Robot charges in Gazebo |
| A7 | Keepout zones: filter mask + `Keepout Filter` config | M7, B11 | Paths avoid the zones |
| M19 | Review A6 + A7 (backup owner of both) | A6, A7 | Merged |

### Phase 5 - Integration & evaluation
| ID | Task | Depends on | Done when |
|---|---|---|---|
| B20 | Lead: trained model inside central brain; policy switch rules/RL by parameter | B16, M17 | Gazebo run driven by RL decisions |
| M20 | Assist: ROS state -> grid tensor conversion; fallback to rules if the model fails | B20 | Fallback tested |
| M21 | Review B20 | B20 | Review notes sent; fixes done |
| B21 | Review M20 | M20 | Review notes sent; fixes done |
| M22 | Lead: full Gazebo run: store, retrieve, charge, keepout, 3 robots, RL policy | B20, A6, A7 | Full run completes without manual help |
| B22 | Assist: scenario script, screen recording, full run on his machine | M22 | Recording saved |
| A8 | Evaluation: RL vs baseline in grid env, calm + peak, several seeds; table + plots | B16, B13 | Results table + plots committed |
| B23 | Review A8 (backup owner of A8) | A8 | Review notes sent; fixes done |

### Phase 6 - Delivery
| ID | Task | Depends on | Done when |
|---|---|---|---|
| B24 | Lead: report structure and final merge | all phase 5 | Report complete |
| M23 | Assist: report sections for own slices; full review of the report | B24 | Sections in; review done |
| M24 | Lead: presentation | all phase 5 | Slides complete |
| B25 | Assist: slides for own slices; demo video edit | M24, B22 | Video + slides done |
| A9 | README (install, run, reproduce) + results section of the report | A8, M22 | README works on a clean clone |
| M25 | Review A9 (backup owner of A9) | A9 | README tested |

## Current phase: 1 - Foundations & contracts
- Goal: everyone has the foundations and the shared agreements needed to work in parallel.
- Done when: M1-M5, B1-B4, A1-A3 done.
- Prerequisite knowledge (gaps flagged): RL fundamentals not learned yet; teach from the math, one concept at a time.

Gaps for later phases (flag again when the task starts):
- Phase 2: SDF world files, `SLAM Toolbox`, Gymnasium env API, launch files in our own package + `colcon build`.
- Phase 3: `namespaces`, multi-robot TF with one shared `map` frame; battery dynamics in a grid env.
- Phase 4: CNN as a Q-network, fully convolutional output; ROS 2 Python nodes, topics/services/actions, `Nav2 Simple Commander`; costmap filters.

## Final decisions
- D1: Simulation only; no hardware delivery.
- D2: Motion, obstacle avoidance and keepout use Nav2, not RL.
- D3: RL decides robot assignment and storage slot only; trained outside Gazebo in a grid env.
- D4: Retrieval added; storage decisions are judged by retrieval results.
- D5: Q-network is a CNN over the grid as a multi-channel image (occupancy, robots, customer, battery). Reasons: weight sharing, works on a changed layout (fully convolutional), heat map explains decisions.
- D6: Battery + charging added; battery is a software counter. RL or rule for charging: decided at B16.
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

## Completed phases
- Old plan 1-2: environment set up (WSL2, ROS 2 Jazzy, Gazebo Harmonic, Nav2, TB4 sim) on Mohammed's machine; one robot navigated to a goal (2026-11-08). Concepts Gazebo, RViz, TF solid for Mohammed.
