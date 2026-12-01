# Data Contract — Smart Warehouse Robots
Version: 0.4 (for review) | Date: 2026-12-01 | Owner: Baraa (B3) | Reviewers: Mohammed (M5), Ahmad (A3)

## What changed in 0.4 (answers to the third M5 review)
- D17 (direct delivery) agreed by all three members and added to MASTER.md v1.1
  in a separate PR; the scope note now points to it (section 8.1).
- The route of a box is chosen once, from the order of events in the list, and never changes.
  The grid env and the ROS brain always choose the same route; example added (section 8.1).
- Metrics use the `time_s` of events, not the time they are revealed (section 8.3).
- Number fields accept whole numbers (e.g. `100`), never `true` or `false` (section 2, rule 8).

## What changed in 0.3 (answers to the second M5 review)
- Box routing is a fixed rule, not a policy choice (section 8.1). The policy still decides
  only the robot and the storage slot (D3).
- Direct delivery to a waiting customer is kept: agreed by the team on 2026-12-01.
  It is a scope change; it is now D17 in MASTER.md v1.1 (see 0.4).
- No boxes are brought to the door before the customer arrives (section 8.1).
- Handover is defined: all three conditions must hold (section 8.2). Times cannot be negative.
- Event timing: an event is never revealed before its `time_s`; steps round up; all events
  with the same time are processed before the next decision (section 3).
- The policy may not use `seed` or `generator`; it may use `box_capacity`; the list covers
  contract data only, not warehouse state (section 3).
- Types of all top-level and `generator` fields are given and checked (sections 4 and 9).
- `total_boxes` and `containers_filled` are kept on purpose, as a check (section 6.3).
- "Not optimised alone" removed from the metrics.

## What changed in 0.2 (answers to the first M5 review)
- Visibility rule added; complete validity rules; `box_capacity`, `periods` and `generator`
  added; equal times follow list order; rejected containers are replaced; one
  `customer_arrived` per order; scenarios in memory for training and as files for evaluation;
  order preparation time defined; B8 stub listed as producer; complete example added;
  line-link claim limited to what the contract supports.

## 1. Purpose
Defines the data that enters the warehouse from outside:
customers, orders, boxes, and customer arrivals.

- Producers: order generator (A4). Until A4 is ready, the B8 stub is a temporary
  producer and must follow this contract exactly.
- Consumers: grid env (B8, M13), central brain ROS node (M17), evaluation (A8).

### Link to the graduation line
Field names and meanings follow the ALMAS line (communication map v1), so the same
data can later come from the real line. What is not supported yet:
- the contract describes a scenario prepared before the run; a real line sends data live;
- `pickup_time_s` and `customer_arrived` have no source on the line yet.
A live link is out of scope (D10: optional at the end; D15: scope frozen).

## 2. General rules
- Field names: English, `snake_case`.
- Time: seconds since simulation start, float, `>= 0`. Time fields end with `_s`.
  Each consumer converts to its own unit internally (e.g. the env converts seconds to steps).
- All numbers are finite (no NaN, no Infinity).
- Float fields also accept whole numbers (`100` is the same as `100.0`).
  `true` and `false` are never accepted as numbers.
- IDs: positive integers, unique within one scenario, never changed.
- Real values only: no scaled integers (no `x100`, no `0.1 g` units).
- Each fact lives in one place; other records point to it by ID.
  Exception: `total_boxes` and `containers_filled` (section 6.3), kept on purpose as a check.
- Event order: the order in the `events` list is the true order.
  If two events have the same `time_s`, the earlier one in the list happened first.
  Consumers must keep this order. "Before" and "after" in this contract mean
  position in the list.
- The warehouse records its own times (box entered, stored, left; order delivered)
  in the metrics log (B13), not in this contract.
- A consumer that does not support `contract_version` must stop with a clear error.

## 3. Visibility rule (what the policy may use)
This section is about data in this contract only. The policy still uses the warehouse
state (robots, battery, shelf slots, boxes in the warehouse), as in D5.

### 3.1 When an event happens
- An event is never revealed before its `time_s`.
- A consumer that works in steps reveals an event at the first step whose time is
  `>= time_s` (round up, never down).
- All events with the same reveal time are processed in list order before the next
  decision. The policy never decides between two events that have the same time.
- This rule is the same in the grid env and in the ROS brain.

### 3.2 What the policy may use
- every event already revealed, including a customer who already arrived and is waiting;
- the fields of those events, e.g. `pickup_time_s` of placed orders;
- `box_capacity`.

### 3.3 What the policy may never use
- events not yet revealed (e.g. when a customer will really arrive);
- `periods` (the policy must sense load from what it sees, as on a real line);
- `seed` and `generator` (with them, future events can be recreated).

The same rules apply to the RL policy and to the baseline.

## 4. Scenario
A scenario has this structure:

```json
{
  "contract_version": "0.4",
  "generator": { "name": "order_generator", "version": "0.1", "settings": {} },
  "seed": 42,
  "box_capacity": 6,
  "periods": [
    { "name": "calm", "start_time_s": 0.0 },
    { "name": "peak", "start_time_s": 3600.0 }
  ],
  "customers": [],
  "events": []
}
```

| Field                | Type   | Values                                             |
|----------------------|--------|----------------------------------------------------|
| `contract_version`   | string | a version the consumer supports                    |
| `generator.name`     | string | not empty                                          |
| `generator.version`  | string | not empty                                          |
| `generator.settings` | object | all settings used (may be empty for hand-made files) |
| `seed`               | int    | >= 0                                               |
| `box_capacity`       | int    | >= 1                                               |
| `periods`            | list   | see below                                          |
| `customers`          | list   | section 5                                          |
| `events`             | list   | section 6                                          |

- With the same generator version, settings and seed, the generator must produce
  the same scenario.
- `box_capacity`: containers per box (size of the line's output tray). All code reads
  it from here; nobody writes 6 in code.
- `periods`: calm and peak periods of the run, in time order. A run with one period
  has one entry. Each entry: `name` (`calm` or `peak`), `start_time_s` (float).
- How a scenario is passed:
  - Training: the generator passes it in memory (same structure), no file needed.
  - Evaluation and tests: saved as `scenario_<name>_seed<N>.json`, so the RL policy
    and the baseline face exactly the same scenario.
- The whole scenario is prepared before the run, but consumers reveal each event only
  when its time comes (section 3).

## 5. Customer
| Field         | Type   | Unit / values      | Notes        |
|---------------|--------|--------------------|--------------|
| `customer_id` | int    | > 0, unique        |              |
| `name`        | string | not empty          | display only |

## 6. Events
Every event has the same envelope:

```json
{ "time_s": 100.0, "type": "box_arrived", "data": { "order_id": 17, "box_index": 1, "containers": 6 } }
```

`type` is one of: `order_placed`, `box_arrived`, `order_completed`, `customer_arrived`.
`data` has exactly the fields of its type.

### 6.1 `order_placed`
A customer orders from the line.

| Field                  | Type     | Unit / values                                  |
|------------------------|----------|------------------------------------------------|
| `order_id`             | int      | > 0, unique, increasing in event order         |
| `customer_id`          | int      | must exist in `customers`                      |
| `color_lab`            | float[3] | `[L, a, b]`, real values; L 0..100, a and b -128..127 |
| `containers_requested` | int      | >= 1                                           |
| `pickup_time_s`        | float    | > `time_s` of this event                       |

`pickup_time_s` is the time the customer said he will come.

### 6.2 `box_arrived`
A box of finished containers reaches the warehouse pickup point.
The robot carries the whole box, not single containers.

| Field        | Type | Unit / values                              |
|--------------|------|--------------------------------------------|
| `order_id`   | int  | its `order_placed` is earlier in the list  |
| `box_index`  | int  | 1, 2, 3 ... within the order               |
| `containers` | int  | 1..`box_capacity`                          |

Box key = (`order_id`, `box_index`).
Customer, colour and pickup time are read from the order through `order_id`.

### 6.3 `order_completed`
The line finished the order; no more boxes will come for it.

| Field               | Type | Unit / values                                    |
|---------------------|------|--------------------------------------------------|
| `order_id`          | int  | must exist                                       |
| `total_boxes`       | int  | = number of its `box_arrived` events             |
| `containers_filled` | int  | = sum of `containers` over its boxes             |

Both values can be calculated from the order and `box_capacity`. They are repeated on
purpose, as a check that the line produced what was ordered (rules 21 and 22).

### 6.4 `customer_arrived`
The customer is at the delivery door asking for an order.

| Field      | Type | Unit / values |
|------------|------|---------------|
| `order_id` | int  | must exist    |

- One event per order. A customer who comes once for two orders gives two events
  with the same `time_s`.
- The actual arrival may differ from `pickup_time_s` (early or late).
- The customer may arrive before `order_completed`; he then waits.

## 7. Line behaviour assumed (decided by B3 lead)
- A rejected container is replaced by the line. Orders are never short:
  `containers_filled = containers_requested`, and every order has at least one box.
  So `total_boxes = ceil(containers_requested / box_capacity)` is known from `order_placed`.
- One box holds containers of one order only. Every box is full except possibly
  the last box of its order.
- Box size = the line's output tray. The tray is marked "deferred" on the real line;
  the simulation assumes it exists.

## 8. Warehouse behaviour this contract assumes
These rules are fixed. They are the same for the RL policy and the baseline, and the same
in the grid env and the ROS brain. The policy decides only the robot and the storage slot (D3).

### 8.1 Box routing
When a box is revealed at the pickup point:
- If the `customer_arrived` of its order is already revealed (the customer is waiting),
  the box goes straight to the door. The policy chooses only the robot.
- Otherwise, the box is stored on a shelf. The policy chooses the robot and the slot.

When the route is chosen:
- once, when the `box_arrived` event is processed;
- "already revealed" means: the `customer_arrived` of the same order is earlier in the
  event list than this `box_arrived`. If both have the same `time_s`, the list order decides;
- the route never changes later: not while the box waits at the pickup point, and not
  while it is carried. A box routed to a shelf is stored, then retrieved as usual.

Because the route depends only on the order of events in the list (not on steps or on
when a decision is made), the grid env and the ROS brain always choose the same route.

Example: a box arrives at 101 s and its customer at 104 s. The grid env uses 5 s steps,
so it reveals both events at 105 s; ROS reveals them at 101 s and 104 s.
`box_arrived` is earlier in the list, so both choose the shelf.

Retrieval of stored boxes starts only after the `customer_arrived` of their order is revealed.
No box is brought to the door before its customer arrives.

Scope note: direct delivery to a waiting customer is decision D17, agreed by all three
members on 2026-12-01 and added to MASTER.md v1.1 (separate PR). This contract is
merged after that PR.

### 8.2 Handover
An order is handed over at the first moment when all three are true:
1. its `customer_arrived` is revealed;
2. its `order_completed` is revealed;
3. all `total_boxes` of its boxes are at the door.

Delivered time = that moment. It is never earlier than `customer_arrived` or `order_completed`.

### 8.3 Metrics (B13)
Event times in the metrics are the `time_s` of the events, not the time they are revealed.
Results are still never negative, because no event is revealed before its `time_s`.

- Order preparation time = delivered time − max(`customer_arrived` time, `order_completed` time).
  This is the time the warehouse is responsible for. It is never negative.
- Customer waiting time = delivered time − `customer_arrived` time. Reported only.
  It is never negative.

## 9. Validity rules (checked by the generator's validator, A4; the B8 stub must pass them too)
Scenario
1. All top-level fields exist: `contract_version`, `generator`, `seed`, `box_capacity`,
   `periods`, `customers`, `events`.
2. `contract_version` is a string, and the consumer supports it.
3. `generator` is an object with `name` (non-empty string), `version` (non-empty string)
   and `settings` (object).
4. `seed` is an int >= 0.
5. `box_capacity` is an int >= 1.
6. `periods` is a non-empty list; each entry has `name` (`calm` or `peak`) and
   `start_time_s` (float); the first `start_time_s` is 0; start times strictly increase.
7. `customers` and `events` are lists.
8. All numbers are finite. Float fields accept int values; `true` and `false` are rejected
   for every number field.

Customers
9. `customer_id` is an int > 0 and unique; `name` is a non-empty string.

Events (all)
10. `time_s >= 0` and non-decreasing along the list.
11. `type` is one of the four types; `data` has exactly its fields, with the right types.

`order_placed`
12. `order_id` is an int > 0, unique, and increasing along the list.
13. `customer_id` exists in `customers`.
14. `color_lab` has 3 numbers; L in 0..100; a and b in -128..127.
15. `containers_requested` is an int >= 1.
16. `pickup_time_s > time_s`.

`box_arrived`
17. Its `order_placed` is earlier in the list.
18. `box_index` starts at 1 for each order and increases by 1, no gaps, no repeats.
19. `containers` is in 1..`box_capacity`.
20. Every box is full (`box_capacity`) except possibly the last box of its order.

`order_completed`
21. Exactly one per order, after its last `box_arrived`; no `box_arrived` of that order after it.
    `total_boxes` = number of its `box_arrived` events = `ceil(containers_requested / box_capacity)`.
22. `containers_filled` = sum of `containers` of its boxes = `containers_requested`.

`customer_arrived`
23. Exactly one per order, after its `order_placed`.

End of scenario
24. Every placed order has its `order_completed` and its `customer_arrived`.

## 10. Example scenario (valid; use it as a test for A4 and the B8 stub)
One customer, one order of 8 containers, so 2 boxes (6 + 2). The customer comes 100 s late,
so both boxes are stored first and retrieved after he arrives.

```json
{
  "contract_version": "0.4",
  "generator": { "name": "example", "version": "0.1", "settings": {} },
  "seed": 0,
  "box_capacity": 6,
  "periods": [ { "name": "calm", "start_time_s": 0.0 } ],
  "customers": [ { "customer_id": 1042, "name": "Abu Ahmad" } ],
  "events": [
    { "time_s": 0.0, "type": "order_placed",
      "data": { "order_id": 17, "customer_id": 1042, "color_lab": [52.34, -10.5, -35.2],
                "containers_requested": 8, "pickup_time_s": 3600.0 } },
    { "time_s": 100.0, "type": "box_arrived",
      "data": { "order_id": 17, "box_index": 1, "containers": 6 } },
    { "time_s": 160.0, "type": "box_arrived",
      "data": { "order_id": 17, "box_index": 2, "containers": 2 } },
    { "time_s": 160.0, "type": "order_completed",
      "data": { "order_id": 17, "total_boxes": 2, "containers_filled": 8 } },
    { "time_s": 3700.0, "type": "customer_arrived",
      "data": { "order_id": 17 } }
  ]
}
```

## 11. Source on the graduation line
| Contract field                                  | Line source                             |
|-------------------------------------------------|-----------------------------------------|
| `customer_id`, `name`                           | web app accounts (Pi side)              |
| `order_id`, `color_lab`, `containers_requested` | order block (block 6)                   |
| `pickup_time_s`                                 | none yet (web app, future)              |
| `box_arrived`                                   | built from container records (block 3)  |
| `order_completed`                               | order record (block 4)                  |
| `customer_arrived`                              | none yet (web app / door, future)       |
| `box_capacity`                                  | output tray size                        |
| all times                                       | Pi clock (RTC) minus run start          |

D10 (match with the communication map, including the rejected-container answer in
section 7) is checked separately by Mohammed.
