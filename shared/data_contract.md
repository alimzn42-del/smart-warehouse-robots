# Data Contract — Smart Warehouse Robots
Version: 0.1 (for review) | Date: 2026-12-01 | Owner: Baraa (B3) | Reviewers: Mohammed (M5), Ahmad (A3)

## 1. Purpose
Defines the data that enters the warehouse from outside:
customers, orders, boxes, and customer arrivals.

- Producer: order generator (A4).
- Consumers: grid env (B8, M13), central brain ROS node (M17), evaluation (A8).

Fields follow the ALMAS graduation line (communication map v1),
so a real line can replace the generator later without changing any consumer.

## 2. General rules
- Field names: English, `snake_case`.
- Time: seconds since simulation start, float, `>= 0`. Time fields end with `_s`.
  Each consumer converts to its own unit internally (e.g. the env converts seconds to steps).
- IDs: positive integers, never reused, never changed.
- Real values only: no scaled integers (no `x100`, no `0.1 g` units).
- Each fact lives in one place; other records point to it by ID.
- The warehouse records its own times (stored on shelf, delivered at door) in the
  metrics log (B13), not in this contract.

## 3. Scenario file
One JSON file per scenario: `scenario_<name>_seed<N>.json`

```json
{
  "contract_version": "0.1",
  "seed": 42,
  "period": "calm",
  "customers": [],
  "events": []
}
```

- `period`: `"calm"` or `"peak"`.
- `events` are sorted by `time_s` (non-decreasing).
- The whole scenario is generated up front, so the RL policy and the baseline
  face exactly the same orders. Consumers reveal each event only when its time comes.

## 4. Customer
| Field         | Type   | Unit / values | Notes        |
|---------------|--------|---------------|--------------|
| `customer_id` | int    | > 0, unique   |              |
| `name`        | string |               | display only |

## 5. Events
Every event has the same envelope:

```json
{ "time_s": 100.0, "type": "box_arrived", "data": { } }
```

### 5.1 `order_placed`
A customer orders from the line.

| Field                  | Type     | Unit / values                     |
|------------------------|----------|-----------------------------------|
| `order_id`             | int      | > 0, unique, increasing           |
| `customer_id`          | int      | must exist in `customers`         |
| `color_lab`            | float[3] | `[L, a, b]`, real values; L 0..100 |
| `containers_requested` | int      | >= 1                              |
| `pickup_time_s`        | float    | > `time_s` of this event          |

`pickup_time_s` is the time the customer said he will come.
It is the only customer timing the RL policy may see when storing.

### 5.2 `box_arrived`
A box of finished containers reaches the warehouse pickup point.
The robot carries the whole box, not single containers.

| Field        | Type | Unit / values                              |
|--------------|------|--------------------------------------------|
| `order_id`   | int  | must exist (`order_placed` came earlier)   |
| `box_index`  | int  | 1, 2, 3 ... within the order               |
| `containers` | int  | 1..6                                       |

Box key = (`order_id`, `box_index`).
Customer, colour and pickup time are read from the order through `order_id`.

### 5.3 `order_completed`
The line finished the order; no more boxes will come for it.

| Field               | Type | Unit / values                                  |
|---------------------|------|------------------------------------------------|
| `order_id`          | int  | must exist                                     |
| `total_boxes`       | int  | = number of `box_arrived` events for the order |
| `containers_filled` | int  | = sum of `containers` over its boxes           |

An order can be delivered only after this event and after all its boxes are stored.

### 5.4 `customer_arrived`
The customer is at the delivery door asking for his order.

| Field      | Type | Unit / values |
|------------|------|---------------|
| `order_id` | int  | must exist    |

- The actual arrival may differ from `pickup_time_s` (early or late).
- The customer may arrive before `order_completed`; he then waits.
- Consumers must not use this event before its time comes.

## 6. Validity rules (checked by the generator's validator, A4)
1. Events are sorted by `time_s`.
2. `order_placed` comes before any other event of the same order.
3. `box_index` starts at 1 and has no gaps.
4. One box holds containers of one order only.
5. Every box is full (6 containers) except possibly the last box of its order.
6. `order_completed` comes after the last `box_arrived` of that order.
7. `containers_filled <= containers_requested`.
8. Exactly one `order_completed` and one `customer_arrived` per order.

## 7. Source on the graduation line
| Contract field                                  | Line source                            |
|-------------------------------------------------|----------------------------------------|
| `customer_id`, `name`                           | web app accounts (Pi side)             |
| `order_id`, `color_lab`, `containers_requested` | order block (block 6)                  |
| `pickup_time_s`                                 | not on the line yet (web app, future)  |
| `box_arrived`                                   | built from container records (block 3) |
| `order_completed`                               | order record (block 4)                 |
| all times                                       | Pi clock (RTC) minus run start         |

## 8. Open questions
- Q1 (Mohammed, M5): when a container is rejected, does the line fill a replacement,
  or does the order finish short? The contract allows both (rule 7).
- Q2: the output tray is marked "deferred" on the line; the warehouse assumes
  boxes of up to 6 containers exist.
