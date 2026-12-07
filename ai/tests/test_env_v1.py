"""Checks for the grid env v1 (task B8). Run from the repo root:
    python3 -m ai.tests.test_env_v1
"""
import copy
import json
import tempfile
from pathlib import Path

import numpy as np
import yaml
from gymnasium.utils.env_checker import check_env

from ai.envs.warehouse_env import DEFAULT_CONFIG_PATH, REPO_ROOT, WarehouseEnv, load_config
from shared.order_generator import generate, validate
from shared.order_generator.rules import CONTRACT_VERSION

EXAMPLE = REPO_ROOT / "shared" / "order_generator" / "examples" / "valid_example.json"


def run_day(env, rng, seed=None, options=None):
    """Play one day with random allowed actions; return (decisions, end, info)."""
    obs, info = env.reset(seed=seed, options=options)
    decisions, terminated, truncated = 0, False, False
    while not (terminated or truncated):
        action = rng.choice(np.flatnonzero(info["action_mask"]))
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        decisions += 1
    return decisions, "terminated" if terminated else "truncated", info


def full_warehouse_scenario():
    """Fills all 36 slot levels, then two waiting orders need a slot for their last box.

    Orders 1 and 2 (3 boxes each) have 2 boxes stored before the warehouse is full.
    Orders 3-13 fill the other 34 levels. Orders 14 and 15 then queue 6 boxes, and only
    after them come the last boxes of orders 1 and 2. Customers 1 and 2 arrive first,
    the others later. Before the fix the slots freed by orders 1 and 2 went to orders
    14 and 15, orders 1 and 2 held 6 of the 8 door places, every other order needed 3:
    the robot stopped (1/15 orders by the time limit).
    """
    cap, gap = 6, 100.0
    boxes = {**{o: 3 for o in range(1, 13)}, 13: 2, 14: 3, 15: 3}
    seq = [(1, 1), (1, 2), (2, 1), (2, 2)]
    seq += [(o, k) for o in range(3, 13) for k in (1, 2, 3)] + [(13, 1), (13, 2)]
    seq += [(o, k) for o in (14, 15) for k in (1, 2, 3)] + [(1, 3), (2, 3)]
    t_box = {box: 10.0 + i * gap for i, box in enumerate(seq)}
    t_end = 10.0 + len(seq) * gap
    customer = {o: t_end + 1500 for o in boxes}
    customer.update({1: t_end + 100, 2: t_end + 110, 13: t_end + 3000})

    events = [{"time_s": 1.0, "type": "order_placed", "data": {
        "order_id": o, "customer_id": 1001 + o % 10, "color_lab": [50.0, 0.0, 0.0],
        "containers_requested": n * cap, "pickup_time_s": customer[o]}}
        for o, n in boxes.items()]
    for (o, k), t in t_box.items():
        events.append({"time_s": t, "type": "box_arrived",
                       "data": {"order_id": o, "box_index": k, "containers": cap}})
        if k == boxes[o]:
            events.append({"time_s": t, "type": "order_completed", "data": {
                "order_id": o, "total_boxes": k, "containers_filled": k * cap}})
    events += [{"time_s": t, "type": "customer_arrived", "data": {"order_id": o}}
               for o, t in customer.items()]
    rank = {"order_placed": 0, "box_arrived": 1, "customer_arrived": 1, "order_completed": 2}
    events.sort(key=lambda e: (e["time_s"], rank[e["type"]], e["data"]["order_id"],
                               e["data"].get("box_index", 0)))
    scenario = {
        "contract_version": CONTRACT_VERSION,
        "generator": {"name": "full_warehouse_check", "version": "0.1", "settings": {}},
        "seed": 0, "box_capacity": cap,
        "periods": [{"name": "calm", "start_time_s": 0.0}],
        "customers": [{"customer_id": 1000 + i, "name": f"Customer {i}"} for i in range(1, 11)],
        "events": events,
    }
    assert validate(scenario) == []
    return scenario


def check_full_warehouse(env):
    """No deadlock when every slot level is full (first free slot each time)."""
    obs, info = env.reset(options={"scenario": full_warehouse_scenario()})
    last_level_filled, done = False, False
    while not done:
        free = np.flatnonzero(info["action_mask"])
        last_level_filled |= len(free) == 1
        obs, reward, terminated, truncated, info = env.step(free[0])
        done = terminated or truncated
    print(f"full warehouse: {'terminated' if terminated else 'truncated'} at {info['time_s']} s, "
          f"orders {info['orders_delivered']}/{info['orders_total']}")
    assert last_level_filled, "the scenario must fill all slot levels"
    assert terminated and info["orders_delivered"] == info["orders_total"]


def check_config_validation():
    """true/false are not numbers; wrong shapes give ValueError, not TypeError."""
    base = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    bad = [("time", "move_cell_s", True), ("time", "shelf_handling_s", 10),
           ("time", "shelf_handling_s", [10, True]), ("reward", "box_wait_per_min", False),
           ("reward", "customer_wait_per_min", "1"), ("reward", "customer_wait_per_min", float("nan"))]
    with tempfile.TemporaryDirectory() as folder:
        for section, key, value in bad:
            cfg = copy.deepcopy(base)
            cfg[section][key] = value
            path = Path(folder) / "env.yaml"
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            try:
                load_config(path)
            except ValueError:
                continue
            raise AssertionError(f"{section}.{key} = {value!r} was accepted")
    print("config validation: bad values rejected")


def check_scale_mismatch(env):
    """A replayed scenario with other generator settings is refused."""
    scenario = generate(0, {"late_wait_s": [60.0, 3600.0]})
    try:
        env.reset(options={"scenario": scenario})
    except ValueError:
        print("scale check: scenario with other late_wait_s refused")
        return
    raise AssertionError("scenario with other observation scales was accepted")


def check_customer_signals(env):
    """time_to_customer is 0 once the customer is here; one person counts once."""
    env.reset(seed=0)
    order = env.orders[env.pending_box["order_id"]]
    order["customer_time"] = env.t
    assert env._observation()[env.ch["time_to_customer"]].max() == 0.0
    order["customer_time"] = None

    waiting = [o for o in env.orders.values() if not o["delivered"]][:2]
    for o in waiting:
        o["customer_time"], o["customer_id"] = env.t, 4242
    assert env._customers_waiting() == 1
    print("customer signals: arrived -> 0, one person waiting for two orders -> 1")


def check_no_decision_day():
    """A day with no box to store: reset retries, then raises; step then refuses to run."""
    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["generator_settings"] = {"early_customer_share": 1.0}   # every box goes to the door
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "env.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        env = WarehouseEnv(config_path=path)
    try:
        env.reset(seed=0)
        raise AssertionError("reset accepted days with no decision")
    except ValueError:
        pass
    try:
        env.step(0)
        raise AssertionError("step ran after a failed reset")
    except RuntimeError:
        pass
    print("no-decision day: reset retries then raises, step refuses")


def main():
    env = WarehouseEnv()
    check_env(env, skip_render_check=True)
    print("check_env passed")

    rng = np.random.default_rng(0)
    for seed in range(5):
        decisions, end, info = run_day(env, rng, seed=seed)
        print(f"day {seed}: {decisions} decisions, {end} at {info['time_s']} s, "
              f"orders {info['orders_delivered']}/{info['orders_total']}")

    with open(EXAMPLE, encoding="utf-8") as f:
        decisions, end, info = run_day(env, rng, options={"scenario": json.load(f)})
    print(f"contract example: {decisions} decisions, {end}, "
          f"orders {info['orders_delivered']}/{info['orders_total']}")
    assert (decisions, end, info["orders_delivered"]) == (2, "terminated", 1)

    check_full_warehouse(env)
    check_config_validation()
    check_scale_mismatch(env)
    check_customer_signals(env)
    check_no_decision_day()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()