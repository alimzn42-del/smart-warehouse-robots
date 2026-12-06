"""Order generator: builds a scenario in the format of shared/data_contract.md.

generate(seed, settings) returns a scenario dict.
Same seed + same generator version + same settings -> same scenario.
"""
import copy
import json
import os
import random
import math

from .rules import CONTRACT_VERSION
from .validator import validate

GENERATOR_NAME = "order_generator"
GENERATOR_VERSION = "0.1"

# Every number the team left open lives here. All of it is copied into generator.settings.
DEFAULT_SETTINGS = {
    "box_capacity": 6,               # containers per box (read by everyone from the scenario)
    "duration_s": 7200.0,            # new orders are placed until this time
    "peak_start_time_s": 3600.0,     # calm before this time, peak after it
    "calm_orders_per_hour": 6.0,
    "peak_orders_per_hour": 20.0,
    "n_customers": 10,
    "min_containers": 1,             # per order
    "max_containers": 14,
    "first_box_delay_s": [60.0, 180.0],    # order placed -> first box arrives
    "box_gap_s": [30.0, 90.0],             # between boxes of the same order
    "early_customer_share": 0.3,     # share of orders whose customer waits before the first box
    "late_wait_s": [60.0, 1800.0],   # other customers arrive this long after the first box
    "pickup_error_s": 300.0,         # pickup_time_s differs from the arrival by up to +/- this
    "time_decimals": 1,              # all times are rounded to this many decimals
}

# Order of events that share the same time (causal order).
# Tie-break key: (time_s, rank, order_id, box_index).
# customer_arrived uses box_index 0. So if a customer arrives at the same instant
# as their own first box, the customer wins -> that box is delivered direct (D17).
RANK_PLACED, RANK_BOX_OR_CUSTOMER, RANK_COMPLETED = 0, 1, 2


def _check_settings(cfg):
    """Validate types and ranges of all settings, raising ValueError on failure."""
    def _is_int(v):
        return isinstance(v, int) and not isinstance(v, bool)

    def _is_num(v):
        return (
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
        )

    for key in ("box_capacity", "n_customers", "min_containers",
                "max_containers", "time_decimals"):
        if not _is_int(cfg[key]):
            raise ValueError(f"{key} must be an int, got {cfg[key]!r}")

    for key in ("duration_s", "peak_start_time_s", "calm_orders_per_hour",
                "peak_orders_per_hour", "early_customer_share",
                "pickup_error_s"):
        if not _is_num(cfg[key]):
            raise ValueError(f"{key} must be a finite number, got {cfg[key]!r}")

    for key in ("first_box_delay_s", "box_gap_s", "late_wait_s"):
        v = cfg[key]
        if not isinstance(v, list) or len(v) != 2 or not all(_is_num(x) for x in v):
            raise ValueError(f"{key} must be a list of two finite numbers, got {v!r}")

    if cfg["box_capacity"] < 1:
        raise ValueError("box_capacity must be >= 1")
    if cfg["n_customers"] < 1:
        raise ValueError("n_customers must be >= 1")
    if cfg["time_decimals"] < 0:
        raise ValueError("time_decimals must be >= 0")
    if cfg["min_containers"] < 1 or cfg["max_containers"] < cfg["min_containers"]:
        raise ValueError("container range must satisfy "
                         "1 <= min_containers <= max_containers")
    if cfg["duration_s"] <= 0 or cfg["duration_s"] > 1e6:
        raise ValueError("duration_s must be > 0 and <= 1,000,000")
    if not (0 < cfg["peak_start_time_s"] < cfg["duration_s"]):
        raise ValueError("peak_start_time_s must satisfy "
                         "0 < peak_start_time_s < duration_s")
    if cfg["calm_orders_per_hour"] <= 0:
        raise ValueError("calm_orders_per_hour must be > 0")
    if cfg["peak_orders_per_hour"] <= 0:
        raise ValueError("peak_orders_per_hour must be > 0")
    if not 0 <= cfg["early_customer_share"] <= 1:
        raise ValueError("early_customer_share must be between 0 and 1")
    if cfg["pickup_error_s"] < 0:
        raise ValueError("pickup_error_s must be >= 0")
    for key in ("first_box_delay_s", "box_gap_s", "late_wait_s"):
        low, high = cfg[key]
        if not 0 < low <= high:
            raise ValueError(f"{key} must be [low, high] with 0 < low <= high")
    if cfg["first_box_delay_s"][0] < 5:
        raise ValueError("first_box_delay_s low value must be >= 5")


def generate(seed, settings=None):
    """Generate a valid scenario for the given seed and settings overrides."""
    cfg = copy.deepcopy(DEFAULT_SETTINGS)
    if settings:
        unknown = set(settings) - set(cfg)
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        cfg.update(copy.deepcopy(settings))

    _check_settings(cfg)

    rng = random.Random(seed)
    cap = cfg["box_capacity"]

    def r(x):
        return round(x, cfg["time_decimals"])

    customers = [
        {"customer_id": 1000 + i, "name": f"Customer {i}"}
        for i in range(1, cfg["n_customers"] + 1)
    ]

    rows = []        # (time_s, rank, order_id, box_index, type, data)
    order_id = 0
    t = 0.0

    while True:
        in_peak = t >= cfg["peak_start_time_s"]
        rate = cfg["peak_orders_per_hour"] if in_peak else cfg["calm_orders_per_hour"]
        gap = rng.expovariate(rate / 3600.0)

        # Peak start logic: the calm rate must not leak into the peak.
        # If a gap from the calm period crosses the peak start, we restart
        # the clock exactly at peak_start_time_s and draw a new (peak) gap.
        if not in_peak and t + gap >= cfg["peak_start_time_s"]:
            t = cfg["peak_start_time_s"]
            continue

        t += gap
        if t >= cfg["duration_s"]:
            break

        order_id += 1
        t0 = r(t)

        containers = rng.randint(cfg["min_containers"], cfg["max_containers"])
        n_boxes = -(-containers // cap)              # ceil without floats
        customer_id = rng.choice(customers)["customer_id"]
        lab = [
            round(rng.uniform(0, 100), 2),
            round(rng.uniform(-128, 127), 2),
            round(rng.uniform(-128, 127), 2),
        ]

        # box arrival times
        box_times = []
        box_t = t0 + rng.uniform(*cfg["first_box_delay_s"])
        for k in range(n_boxes):
            if k > 0:
                box_t += rng.uniform(*cfg["box_gap_s"])
            box_times.append(r(box_t))

        # Customer arrival: waiting before the first box (D17) or after it.
        # If early, we ensure the arrival is strictly before the first box.
        if rng.random() < cfg["early_customer_share"]:
            arrival = rng.uniform(t0 + 1.0, box_times[0] - 1.0)
        else:
            arrival = box_times[0] + rng.uniform(*cfg["late_wait_s"])
        arrival = r(arrival)

        # pickup_time_s: the customer's stated pickup time. Actual arrival differs by up to
        # pickup_error_s in either direction, but the stated time must be strictly after t0.
        # Instead of clamping (which spikes at t0+1 when the customer arrives early),
        # clip only the early-side error so the whole range stays inside (t0, arrival+error].
        err = cfg["pickup_error_s"]
        floor = t0 + 1.0
        err_lo = max(-err, floor - arrival)
        pickup = r(arrival + rng.uniform(err_lo, err))

        rows.append((t0, RANK_PLACED, order_id, 0, "order_placed", {
            "order_id": order_id, "customer_id": customer_id, "color_lab": lab,
            "containers_requested": containers, "pickup_time_s": pickup,
        }))

        left = containers
        for k, bt in enumerate(box_times, start=1):
            n = min(cap, left)                        # every box full except the last
            left -= n
            rows.append((bt, RANK_BOX_OR_CUSTOMER, order_id, k, "box_arrived", {
                "order_id": order_id, "box_index": k, "containers": n,
            }))

        rows.append((box_times[-1], RANK_COMPLETED, order_id, 0, "order_completed", {
            "order_id": order_id, "total_boxes": n_boxes, "containers_filled": containers,
        }))

        rows.append((arrival, RANK_BOX_OR_CUSTOMER, order_id, 0, "customer_arrived", {
            "order_id": order_id,
        }))

    rows.sort(key=lambda row: row[:4])

    scenario = {
        "contract_version": CONTRACT_VERSION,
        "generator": {"name": GENERATOR_NAME, "version": GENERATOR_VERSION, "settings": cfg},
        "seed": seed,
        "box_capacity": cap,
        "periods": [
            {"name": "calm", "start_time_s": 0.0},
            {"name": "peak", "start_time_s": cfg["peak_start_time_s"]},
        ],
        "customers": customers,
        "events": [{"time_s": row[0], "type": row[4], "data": row[5]} for row in rows],
    }

    problems = validate(scenario)
    if problems:
        raise ValueError("generated scenario is invalid:\n - " + "\n - ".join(problems[:10]))
    return scenario


def save_scenario(scenario, folder, name="default"):
    """Save the scenario as scenario_<name>_seed<N>.json in the folder.

    Evaluation and tests use this file name (contract, section 4).
    """
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"scenario_{name}_seed{scenario['seed']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(scenario, f, indent=2)
    return path


def summary(scenario):
    """Return (orders, boxes, orders whose customer arrived before first box)."""
    orders = boxes = 0
    seen_box, waiting = set(), set()
    for ev in scenario["events"]:
        oid = ev["data"]["order_id"]
        if ev["type"] == "order_placed":
            orders += 1
        elif ev["type"] == "box_arrived":
            boxes += 1
            seen_box.add(oid)
        elif ev["type"] == "customer_arrived" and oid not in seen_box:
            waiting.add(oid)
    return orders, boxes, len(waiting)
