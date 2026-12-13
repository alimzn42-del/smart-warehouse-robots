# Grid env v1 (task B8)

Gymnasium env of the warehouse with **one robot**. The robot stores boxes that
arrive at the pickup point and brings them to the delivery door when their
customer arrives. The policy makes one decision: **the shelf slot and level of
each box that must be stored** (D3). Everything else is a fixed rule, the same
for the RL policy and the rule baseline.

## Run the checks
From the repo root, with the packages in `ai/requirements.txt` installed:
```
python3 -m ai.tests.test_env_v1
```
It runs Gymnasium's `check_env`, five full days with random allowed actions,
and the example scenario of `shared/data_contract.md` (section 10).
It ends with `ALL CHECKS PASSED`.

## Use
```python
from ai.envs import WarehouseEnv
env = WarehouseEnv()
obs, info = env.reset(seed=0)                      # scenario from the A4 generator
obs, info = env.reset(options={"scenario": s})     # or a fixed scenario (evaluation)
obs, reward, terminated, truncated, info = env.step(action)
```
Pick actions only where `info["action_mask"] == 1`; a full slot raises `ValueError`.

## Inputs
| Source | What |
|---|---|
| `shared/layout_spec.yaml` (via `shared/layout/loader.py`) | grid, shelf slots, levels, access cells, pickup, door, door capacity |
| A4 order generator (`shared/order_generator`) | scenario in the `data_contract.md` format |
| `ai/configs/env_v1.yaml` | durations, reward weights, time limit |

## Step
One step = one decision. Inside a step the env clock moves one second at a time
(robot moves, events are revealed, waiting is counted) and stops when a box
must be stored and at least one slot level is free, or when the day ends.

## Action
`Discrete(slots x levels)`. Action `a` -> slot `env.slots[a // levels]`,
level `a % levels` (0 = lower).

## Observation
`Box(0, 1, shape=(channels, height, width), float32)`, channels first (channel, y, x):

| # | Channel | Value |
|---|---|---|
| 0 | blocked | 1 on walls and keepout |
| 1 | shelf | 1 on shelf slots |
| 2 | pickup | 1 on the pickup cell |
| 3 | door | 1 on the delivery door cell |
| 4 | robot | 1 on the robot cell |
| 5 | level_0_full | 1 where the lower level holds or is reserved for a box |
| 6 | level_1_full | same for the upper level |
| 7 | same_order | 1 on slots holding boxes of the order of the box to store |
| 8 | time_to_customer | (stated pickup time - now) / time scale, clipped to 0..1, whole layer; 0 if the customer is already at the door |
| 9 | boxes_coming | boxes of this order not arrived yet / most that can still come, clipped, whole layer |
| 10 | boxes_waiting | boxes at the pickup point / number of slot levels, clipped, whole layer |
| 11 | customers_waiting | customers at the door (distinct `customer_id`; one person waiting for two orders counts once) / door capacity, clipped, whole layer |

The scales are computed when the env starts, from the generator settings
(time scale = `late_wait_s` max + `pickup_error_s`; boxes = `ceil(max_containers /
box_capacity) - 1`) and from the layout (slot levels, door capacity).
Channels 10 and 11 show the load (calm or peak), so the policy can learn when
the slower upper level is harmless and when it causes waiting.

A fixed scenario passed to `reset` must give the same scales: its
`generator.settings` (`late_wait_s`, `pickup_error_s`, `max_containers`) and its
`box_capacity` must match `generator_settings` in the config, otherwise `reset`
raises `ValueError`. So evaluation scenarios use the training settings.

## Reward
For every second between two decisions, minus the weighted waiting minutes of
customers at the door and boxes at the pickup point (weights in the config).
Formula: `docs/theory/rl_equations.md`, section 11. The upper level has no
penalty of its own: it takes longer to handle, and that time shows up as waiting.

## Fixed rules
- Routing (D17, contract 8.1): a box goes straight to the door if its customer
  arrived earlier in the event list; otherwise it is stored. Decided once.
- Task order: waiting customers first (event-list order),
  then storing the boxes at the pickup point (arrival order). One box per trip.
- Motion: shortest path (BFS) over walkable cells.
  Shelf work is done from the slot's access cell.
- Door: an order starts to be brought to the door only if the door has room
  for all its boxes; the room is then reserved until hand-over.
- Full warehouse: a box waits at the pickup point until a slot level frees up.
  The next free slot level goes first to a box of an order that holds door room,
  otherwise to the oldest waiting box.
- No deadlock when the warehouse is full: an order with a box still waiting for
  a slot may reserve door room only if it also has a box on a slot. Taking that
  box frees a slot level, which then goes to the waiting box (rule above). So an
  order that holds door room never waits for a slot that only other orders,
  themselves waiting for door room, could free. Checked by the full-warehouse
  scenario in `ai/tests/test_env_v1.py` (all 36 slot levels full).
- Hand-over (contract 8.2): customer arrived, order completed, all boxes at the door.

## End of a day
- `terminated`: every order of the scenario is handed over.
- `truncated`: the clock reaches `max_episode_s`.

## Known limits of v1
- One robot. At the generator's peak rate one robot often cannot keep up:
  in the check run (`python3 -m ai.tests.test_env_v1`, random actions) days 0 and 3
  reach the time limit. Env v2 (M13) adds 3 robots.
- A generated day with no box to store has no decision to learn from: `reset`
  draws another one, up to 10 times, then raises `ValueError`. A fixed scenario
  with no box to store raises `ValueError` at once. After a failed `reset`,
  `step` raises until the next successful `reset`.
- No battery (A5), no congestion (one robot), no render (M9).
- Waiting before the first decision of a day is not counted in any reward.

# Grid env v2 (M13)

Same warehouse with **3 robots** (`robots.count` in `ai/configs/env_v2.yaml`).
v1 above is untouched. Class `WarehouseEnvV2` in `ai/envs/warehouse_env_v2.py`.

## Run the checks
From the repo root:
```
python -m ai.tests.test_env_v2
```
It checks the spaces, `action_cells`, Gymnasium's `check_env` (through a wrapper that
replaces masked actions), config checks, v1's full-warehouse scenario (no deadlock) and
five random days with `retrieval_policy: rl` and five with `rule`.
It ends with `all checks passed`.

## Decisions (D3)
- Storage: robot + slot level.
- Door box (retrieval or direct delivery): robot. Asked only when
  `retrieval_policy: rl`. With `rule` the first idle robot takes door boxes, like v1.
- If both are due in the same second, the door decision is asked first.
  `info["decision"]` says which one (`"store"` or `"door"`).

## Action
`Discrete(111)`: each robot has 36 slot levels + 1 pickup action = 37.
`a = robot * 37 + k`; `k < 36` is a slot level (slot `k // 2`, level `k % 2`);
`k = 36` is the pickup point (direct-delivery boxes only).
Valid actions are in `info["action_mask"]`; all zeros once the episode has ended.
The mask is required: a door decision allows only one action per robot, and a masked
action raises `ValueError`. So `action_space.sample()` without the mask fails.

`env.action_cells`: array `(111, 3)` = `(q_channel, y, x)` of each action in a fully
convolutional Q-map with `n_q_channels = robots * levels = 6` channels (D5).

## Observation
`Box(0, 1, shape=(21, 10, 16), float32)`, channels first:
blocked, shelf, pickup, door; per robot: position, battery, busy;
level_0_full, level_1_full, same_order, time_to_customer, boxes_coming,
boxes_waiting, customers_waiting, door_decision.

- battery: 1.0 placeholder until A5.
- busy: estimated seconds until the robot is free (current plan + queued tasks;
  future waits unknown) / (`observation.busy_scale_tasks` x the longest single task,
  computed from the layout), clipped to 1. With 8 (the config value) a robot with a
  long queue still differs from a robot with one task; how 8 was chosen is in the config.

## Robots
- `robots.count` must not exceed the parking cells of the layout (one start cell each).
- Each robot has a FIFO task queue. A busy robot may be chosen; there is no queue
  limit (the reward punishes delays).
- Congestion: pickup, door and each slot access cell are locked while a robot works
  there; a robot that arrives waits. Walking is not blocked, so no deadlock.
  Waits per robot in `info["robot_wait_s"]` (for B13 metrics).
- Parking: an idle robot goes to the nearest free parking cell, reserved in robot
  order; new work cancels the parking trip.

## Same as v1
Reward, routing (D17), door capacity and the deadlock guard.

# Grid env v3 (A5)

Same warehouse with 3 robots, but now with **batteries and charging**.
`WarehouseEnvV3` in `ai/envs/warehouse_env_v3.py`.
v1 and v2 above are untouched to keep strict baseline parity.

## Run the checks
From the repo root:
```
python -m ai.tests.test_env_v3
```
It runs Gymnasium's `check_env`, the full-warehouse scenario, and five random days with `retrieval_policy: rl` and five with `rule`. It ends with `all checks passed`.

## New mechanics (Battery & Charging)
- **Battery:** Each robot starts with `max_capacity` (100%). Moving one cell drains `drain_per_cell` (0.5%).
- **Low Battery:** If a robot's battery drops below `low_threshold` (20%), it finishes its current task but takes no new ones. It immediately goes to the nearest free charger. Because the threshold is checked only before a new task, battery can drop to about 2.5% during a task (and if it reaches 0%, the robot keeps working).
- **Charging:** The robot stays at the charger until its battery reaches `charge_until` (95%), then leaves to resume work.
- **Strict Locks:** The environment uses `charger_owner` to reserve a charger. If a robot arrives and both chargers are busy, it waits explicitly (`wait_s += 1`) without stealing the lock from the charging robot.
- All battery numbers live in `ai/configs/env_v3.yaml`.

## Observation
The observation channels are identical to v2, except:
- `battery`: Shows the real battery fraction (0.0 to 1.0), normalized by `max_capacity`, instead of the constant 1.0 placeholder.
- `busy`: The remaining time calculation now adds the time needed to finish charging if the robot is walking to or at a charger.

## Render
Same as v2 (task M9): `WarehouseEnvV3(render_mode=...)`, drawn by `ai/envs/render_v2.py`.
The battery bar of each robot shows the real battery.
```
python -m ai.envs.render_v2 --env v3 --seed 0 --gif ai/results/v3_random_day.gif
```

## Same as v2
Actions (111), Reward (waiting penalties), Routing (D17), door capacity, deadlock guards, and FIFO task queues are strictly untouched. Because the reward and routing are identical to v2, the RL agent's performance in v3 can be directly compared to the baseline.
