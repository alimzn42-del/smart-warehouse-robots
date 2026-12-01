# Data Contract — Smart Warehouse Robots
Version: 0.2 (for review) | Date: 2026-12-01 | Owner: Baraa (B3) | Reviewers: Mohammed (M5), Ahmad (A3)

## What changed in 0.2 (answers to M5 review)
- Visibility rule added (section 3): the policy sees events that already happened,
  including customers already waiting; never future events; never `periods`.
- Validity rules (section 9) now cover every checkable rule in sections 2-6.
- Scenario: `box_capacity`, `periods` (list with start times) and `generator`
  (name, version, settings) added.
- Equal times: the order in the event list decides.
- Rejected containers are replaced by the line: orders are never short,
  every order has at least one box.
- One `customer_arrived` per order; a customer collecting two orders gives two events.
- A box may go straight from the pickup point to the door when its customer is waiting.
- Training passes scenarios in memory; evaluation and tests use saved files.
- Order preparation time defined for B13.
- B8 stub listed as a temporary producer.
- Complete example scenario added (section 10).
- Line-link claim limited to what the contract supports now.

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
- IDs: positive integers, unique within one scenario, never changed.
- Real values only: no scaled integers (no `x100`, no `0.1 g` units).
- Each fact lives in one place; other records point to it by ID.
- Event order: the order in the `events` list is the true order.
  If two events have the same `time_s`, the earlier one in the list happened first.
  Consumers must keep this order. "Before" and "after" in this contract mean
  position in the list.
- The warehouse records its own times (box entered, stored, left; order delivered)
  in the metrics log (B13), not in this contract.
- A consumer that does not support `contract_version` must stop with a clear error.

## 3. Visibility rule (what the policy may use)
At any moment, the decision policy (RL or baseline) may use:
- every event that already happened (earlier in the list), including a customer
  who already arrived and is waiting at the door;
- the fields of those events, e.g. `pickup_time_s` of placed orders.

It may never use:
- events that have not happened yet (e.g. when a customer will really arrive);
- `periods` (the policy must sense load from what it sees, as on a real line).

This rule is the same in the grid env and in the ROS brain.

## 4. Scenario
A scenario has this structure:

```json
{
  "contract_version": "0.2",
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

- `generator`: name, version and all settings used. With the same generator version,
  settings and seed, the generator must produce the same scenario.
- `box_capacity`: containers per box (size of the line's output tray). All code reads
  it from here; nobody writes 6 in code.
- `periods`: calm and peak periods of the run, in time order. A run with one period
  has one entry.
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

## 8. Warehouse behaviour this contract allows
- A box is normally stored on a shelf. If its customer is already waiting and the order
  is ready to hand over, the box may go straight from the pickup point to the door.
  It still counts as entering and leaving the warehouse in the metrics log (B13).
- An order is handed over when all `total_boxes` boxes of it are at the door.
- Metrics (B13), same definitions for the RL policy and the baseline:
  - order preparation time = delivered time − max(`customer_arrived` time, `order_completed` time);
  - customer waiting time = delivered time − `customer_arrived` time (reported, not optimised alone).

## 9. Validity rules (checked by the generator's validator, A4; the B8 stub must pass them too)
Scenario
1. `contract_version` is supported.
2. `box_capacity` is an int >= 1.
3. `periods` is not empty; the first `start_time_s` is 0; start times strictly increase;
   each `name` is `calm` or `peak`.
4. All numbers are finite.

Customers
5. `customer_id` is an int > 0 and unique; `name` is a non-empty string.

Events (all)
6. `time_s >= 0` and non-decreasing along the list.
7. `type` is one of the four types; `data` has exactly its fields, with the right types.

`order_placed`
8. `order_id` is an int > 0, unique, and increasing along the list.
9. `customer_id` exists in `customers`.
10. `color_lab` has 3 numbers; L in 0..100; a and b in -128..127.
11. `containers_requested` is an int >= 1.
12. `pickup_time_s > time_s`.

`box_arrived`
13. Its `order_placed` is earlier in the list.
14. `box_index` starts at 1 for each order and increases by 1, no gaps, no repeats.
15. `containers` is in 1..`box_capacity`.
16. Every box is full (`box_capacity`) except possibly the last box of its order.
17. No `box_arrived` after the `order_completed` of the same order.

`order_completed`
18. Exactly one per order, after its last `box_arrived`.
19. `total_boxes` = number of its `box_arrived` events = `ceil(containers_requested / box_capacity)`.
20. `containers_filled` = sum of `containers` of its boxes = `containers_requested`.

`customer_arrived`
21. Exactly one per order, after its `order_placed`.

End of scenario
22. Every placed order has its `order_completed` and its `customer_arrived`.

## 10. Example scenario (valid; use it as a test for A4 and the B8 stub)
One customer, one order of 8 containers, so 2 boxes (6 + 2). The customer comes 100 s late.

```json
{
  "contract_version": "0.2",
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

D10 (match with the communication map) is checked separately by Mohammed.
