"""Sanity check of grid env v2 (task M9).

A random policy (uniform over the action mask) plays many episodes with both
retrieval policies ("rl" and "rule") on two layouts:
- full: shared/layout_spec.yaml as it is;
- small: the same layout with only SMALL_LAYOUT_SLOTS shelf slots kept (the other
  shelves become walls), so the shelves fill up and the full-shelf code runs.
After every step the invariants below are checked. The first broken invariant
stops the run and prints how to replay it.

Invariants:
- robots stand only on walkable cells (no wall, shelf, keepout);
- every box is in exactly one place, and its state matches that place;
- no box is lost: per order, arrived = waiting + on slot + carried + at door;
- a box belongs to at most one robot; a robot carries at most one box;
- a slot level holds at most one box;
- a work cell is used by one robot at a time (locks);
- D17: no box at the door before its customer arrived; door boxes never get a slot;
- time never goes back and never passes the limit;
- reward is finite and <= 0; observation is float32, in [0, 1], right shape;
- while the episode runs, a decision always has at least one allowed action.

The render check plays one day per mode with and without rendering and requires the
same actions and rewards: drawing must never change the env.

Run from the repo root, with the ai-torch env active:
    python -m ai.scripts.sanity_env_v2 --episodes 20
Replay one episode:
    python -m ai.scripts.sanity_env_v2 --layout small --mode rule --first-seed 137 --episodes 1
"""
import argparse
import os
import sys
import tempfile
import time
from collections import Counter

import numpy as np
import yaml

from ai.envs.warehouse_env_v2 import DEFAULT_CONFIG_PATH, WarehouseEnvV2
from shared.layout.loader import DEFAULT_SPEC_PATH, WALKABLE_TYPES

# Small layout: 2 slots x 2 levels = 4 places, so random play fills them.
SMALL_LAYOUT_SLOTS = 2

# Printed in this order, zeros included, so a missing situation is visible.
COVERAGE_KEYS = [
    "episodes_terminated", "episodes_truncated",
    "decisions_store", "decisions_door",
    "boxes_stored", "boxes_taken_from_shelf", "boxes_shelf_to_door", "boxes_direct_to_door",
    "seconds_all_slots_full", "seconds_door_full", "max_boxes_waiting",
]


def write_temp_yaml(data):
    """Write `data` to a temporary YAML file and return its path (caller removes it)."""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tmp:
        yaml.safe_dump(data, tmp)
    return tmp.name


def small_layout_spec(n_slots):
    """The real layout spec, keeping only the first n_slots shelf cells; the rest become walls."""
    with open(DEFAULT_SPEC_PATH, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    legend = spec["legend"]
    shelf_chars = {c for c, t in legend.items() if t == "shelf_slot"}
    wall_char = next(c for c, t in legend.items() if t == "wall")

    kept = 0
    rows = []
    for row in spec["grid"].rstrip("\n").split("\n"):
        new_row = []
        for char in row:
            if char in shelf_chars:
                if kept < n_slots:
                    kept += 1
                else:
                    char = wall_char
            new_row.append(char)
        rows.append("".join(new_row))
    spec["grid"] = "\n".join(rows) + "\n"
    return spec


def make_env(mode, layout, render_mode=None):
    """Env v2 with the normal config (only retrieval_policy = mode) on the full or small layout."""
    with open(DEFAULT_CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["retrieval_policy"] = mode
    temp_files = [write_temp_yaml(cfg)]
    layout_path = None
    if layout == "small":
        layout_path = write_temp_yaml(small_layout_spec(SMALL_LAYOUT_SLOTS))
        temp_files.append(layout_path)
    try:
        return WarehouseEnvV2(config_path=temp_files[0], layout_path=layout_path,
                              render_mode=render_mode)
    finally:
        for path in temp_files:
            os.remove(path)


def all_boxes(env):
    """Every box the env still holds: pickup queue, slots, robot queues and plans."""
    seen = {}
    candidates = list(env.pickup_queue) + list(env.slot_box)
    for robot in env.robots:
        candidates += [box for _, box in robot["queue"]]
        candidates += [step[3] for step in robot["plan"]]
    for box in candidates:
        if box is not None:
            seen[id(box)] = box
    return list(seen.values())


def work_duration(env, event, box):
    """Full length (s) of a work step, to know if the robot already started it."""
    t = env.cfg["time"]
    if event == "pick_up":
        return t["load_pickup_s"]
    if event == "drop_at_door":
        return t["unload_door_s"]
    _, level = env._slot_of(box["slot"])
    return t["shelf_handling_s"][level]


def check(env, obs, reward, info, prev_t, done):
    """Return the list of broken invariants (empty list = all good)."""
    problems = []
    lay = env.layout

    # Time, reward, observation
    if env.t < prev_t:
        problems.append(f"time went back: {prev_t} -> {env.t}")
    if env.t > env.cfg["time"]["max_episode_s"]:
        problems.append(f"time {env.t} passed the limit {env.cfg['time']['max_episode_s']}")
    if not np.isfinite(reward) or reward > 0:
        problems.append(f"reward must be finite and <= 0, got {reward}")
    if obs.shape != env.observation_space.shape or obs.dtype != np.float32:
        problems.append(f"observation shape/dtype {obs.shape}/{obs.dtype}")
    elif not np.all(np.isfinite(obs)) or obs.min() < 0.0 or obs.max() > 1.0:
        problems.append(f"observation outside [0, 1]: min {obs.min()}, max {obs.max()}")

    # Decision always possible while the episode runs
    if not done:
        if info["decision"] is None:
            problems.append("episode runs but there is no pending decision")
        elif info["action_mask"].sum() == 0:
            problems.append(f"{info['decision']} decision with no allowed action")

    # Robots on walkable cells
    for r, robot in enumerate(env.robots):
        if lay.type_at(*robot["pos"]) not in WALKABLE_TYPES:
            problems.append(f"robot {r} on a {lay.type_at(*robot['pos'])} cell {robot['pos']}")

    # Slot table
    on_slots = Counter(id(box) for box in env.slot_box if box is not None)
    for k, box in enumerate(env.slot_box):
        if box is not None and box["slot"] != k:
            problems.append(f"slot level {k} holds a box whose slot is {box['slot']}")
    if any(n > 1 for n in on_slots.values()):
        problems.append("one box on two slot levels")

    # Pickup queue
    queue_ids = Counter(id(box) for box in env.pickup_queue)
    if any(n > 1 for n in queue_ids.values()):
        problems.append("one box twice in the pickup queue")

    # Who owns which box
    boxes = all_boxes(env)
    owners = Counter()
    for r, robot in enumerate(env.robots):
        refs = {id(box) for _, box in robot["queue"]}
        refs |= {id(step[3]) for step in robot["plan"] if step[3] is not None}
        for i in refs:
            owners[i] += 1
        carried = [box for box in boxes if id(box) in refs and box["state"] == "carried"]
        if len(carried) > 1:
            problems.append(f"robot {r} carries {len(carried)} boxes")

    # Each box: one owner, state matches its place
    names = Counter((box["order_id"], box["box_index"]) for box in boxes)
    for key, n in names.items():
        if n > 1:
            problems.append(f"box {key} exists {n} times")
    for box in boxes:
        name = f"box {box['order_id']}#{box['box_index']}"
        state = box["state"]
        in_queue = id(box) in queue_ids
        if owners[id(box)] > 1:
            problems.append(f"{name} belongs to {owners[id(box)]} robots")
        if (state == "queue") != in_queue:
            problems.append(f"{name} state {state} but in pickup queue: {in_queue}")
        if state == "stored" and (box["slot"] is None or env.slot_box[box["slot"]] is not box):
            problems.append(f"{name} stored but not on its slot {box['slot']}")
        if state == "carried" and owners[id(box)] != 1:
            problems.append(f"{name} carried by no robot")
        if state == "at_door":
            problems.append(f"{name} at the door but still held by the env")
        if box["route"] == "door" and box["slot"] is not None:
            problems.append(f"{name} is a direct-delivery box but got slot {box['slot']} (D17)")

    # Orders: no lost box, D17, door capacity
    held = Counter(box["order_id"] for box in boxes)
    door_boxes = 0
    for oid, order in env.orders.items():
        if held[oid] + order["at_door"] != order["arrived_boxes"]:
            problems.append(f"order {oid}: arrived {order['arrived_boxes']} boxes, "
                            f"held {held[oid]} + at door {order['at_door']}")
        if order["at_door"] > 0 and order["customer_time"] is None:
            problems.append(f"order {oid}: box at the door before the customer (D17)")
        if order["at_door"] > order["total_boxes"]:
            problems.append(f"order {oid}: {order['at_door']} boxes at the door, "
                            f"order has {order['total_boxes']}")
        if not order["delivered"]:
            door_boxes += order["at_door"]
    if door_boxes > lay.delivery_door_capacity:
        problems.append(f"{door_boxes} boxes at the door, capacity {lay.delivery_door_capacity}")

    # Locks: holder stands there and works; a started work step holds its lock
    for cell, r in env.locks.items():
        robot = env.robots[r]
        if robot["pos"] != cell or not robot["plan"] or robot["plan"][0][2] is None:
            problems.append(f"robot {r} holds the lock of {cell} but does not work there")
    for r, robot in enumerate(env.robots):
        if robot["plan"]:
            left, _, event, box = robot["plan"][0]
            if (event is not None and left < work_duration(env, event, box)
                    and env.locks.get(robot["pos"]) != r):
                problems.append(f"robot {r} works at {robot['pos']} without its lock")

    return problems


def install_counters(env, cov):
    """Count events where they happen, not only at decision moments.

    Two env methods are wrapped: our function counts, then calls the original,
    so the env behaves exactly as before.
    - _apply_event: runs once per robot event (store, take, drop at the door).
    - _hand_over: runs every simulated second; used to count seconds in a state.
    Returns `last`, the last counted second; set last["t"] = -1 before each reset.
    """
    original_apply_event = env._apply_event
    original_hand_over = env._hand_over
    last = {"t": -1}

    def counted_apply_event(event, box):
        if event == "store":
            cov["boxes_stored"] += 1
        elif event == "take":
            cov["boxes_taken_from_shelf"] += 1
        elif event == "drop_at_door":
            cov["boxes_direct_to_door" if box["route"] == "door" else "boxes_shelf_to_door"] += 1
        original_apply_event(event, box)

    def counted_hand_over():
        original_hand_over()
        if env.t == last["t"]:          # same second seen again (after a decision)
            return
        last["t"] = env.t
        if all(box is not None for box in env.slot_box):
            cov["seconds_all_slots_full"] += 1
        reserved = sum(o["total_boxes"] for o in env.orders.values()
                       if o["door_reserved"] and not o["delivered"])
        if reserved == env.layout.delivery_door_capacity:
            cov["seconds_door_full"] += 1
        cov["max_boxes_waiting"] = max(cov["max_boxes_waiting"], len(env.pickup_queue))

    env._apply_event = counted_apply_event
    env._hand_over = counted_hand_over
    return last


def check_counters(mode, cov):
    """The counters must agree with each other; if not, the counting is wrong."""
    problems = []
    if cov["episodes_truncated"] == 0:        # every day finished: every box reached the door
        if cov["boxes_stored"] != cov["decisions_store"]:
            problems.append(f"{cov['decisions_store']} store decisions, "
                            f"{cov['boxes_stored']} boxes stored")
        if cov["boxes_taken_from_shelf"] != cov["boxes_stored"]:
            problems.append(f"{cov['boxes_stored']} boxes stored, "
                            f"{cov['boxes_taken_from_shelf']} taken back")
    if mode == "rule" and cov["decisions_door"] != 0:
        problems.append(f"rule mode asked {cov['decisions_door']} door decisions")
    return problems


def fail(layout, mode, seed, step, env, problems):
    print("\nINVARIANT BROKEN")
    print(f"  layout {layout}, mode {mode}, seed {seed}, step {step}, time {env.t} s")
    for p in problems:
        print(f"  - {p}")
    print(f"  replay: python -m ai.scripts.sanity_env_v2 --layout {layout} --mode {mode} "
          f"--first-seed {seed} --episodes 1")
    sys.exit(1)


def run_mode(layout, mode, seeds):
    env = make_env(mode, layout)
    cov = Counter()
    last = install_counters(env, cov)
    start = time.perf_counter()
    for seed in seeds:
        rng = np.random.default_rng(seed)
        last["t"] = -1
        obs, info = env.reset(seed=seed)
        step = 0
        problems = check(env, obs, 0.0, info, 0, done=False)
        while True:
            if problems:
                fail(layout, mode, seed, step, env, problems)
            cov[f"decisions_{info['decision']}"] += 1
            action = int(rng.choice(np.flatnonzero(info["action_mask"])))
            prev_t = env.t
            obs, reward, terminated, truncated, info = env.step(action)
            step += 1
            done = terminated or truncated
            problems = check(env, obs, reward, info, prev_t, done)
            if done:
                if problems:
                    fail(layout, mode, seed, step, env, problems)
                cov["episodes_terminated" if terminated else "episodes_truncated"] += 1
                break
    seconds = time.perf_counter() - start

    print(f"\nlayout {layout}, mode {mode}: {len(seeds)} episodes passed in {seconds:.1f} s "
          f"({seconds / len(seeds):.2f} s per episode)")
    for key in COVERAGE_KEYS:
        print(f"  {key}: {cov[key]}")

    problems = check_counters(mode, cov)
    if problems:
        print("\nCOUNTERS DISAGREE")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)
    return cov


def play_day(env, seed, collect_frames):
    """One random-policy day. Returns the (action, reward) list and the number of frames."""
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    trace = []
    frames = 0
    while True:
        action = int(rng.choice(np.flatnonzero(info["action_mask"])))
        obs, reward, terminated, truncated, info = env.step(action)
        trace.append((action, reward))
        if collect_frames:
            frames += len(env.render())
        if terminated or truncated:
            return trace, frames, env.t


def render_check(seed):
    """Drawing must not change the env: same day with and without render, same actions and rewards."""
    for mode in ("rl", "rule"):
        plain, _, _ = play_day(make_env(mode, "full"), seed, collect_frames=False)
        env = make_env(mode, "full", render_mode="rgb_array_list")
        drawn, frames, end_t = play_day(env, seed, collect_frames=True)
        env.close()
        if plain != drawn:
            print(f"\nRENDER CHANGED THE ENV: mode {mode}, seed {seed}")
            sys.exit(1)
        expected = end_t // env.frame_every_s + 1          # one at t = 0, then every frame_every_s
        if frames != expected:
            print(f"\nRENDER FRAMES: mode {mode}, seed {seed}: {frames} frames, expected {expected}")
            sys.exit(1)
        print(f"render check, mode {mode}, seed {seed}: same day with and without render, "
              f"{frames} frames")


def main():
    parser = argparse.ArgumentParser(description="Random-policy sanity check of grid env v2.")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--mode", choices=["rl", "rule", "both"], default="both")
    parser.add_argument("--layout", choices=["full", "small", "both"], default="both")
    parser.add_argument("--no-render-check", action="store_true",
                        help="skip the render check (one day per mode, about a minute)")
    args = parser.parse_args()

    seeds = range(args.first_seed, args.first_seed + args.episodes)
    modes = ["rl", "rule"] if args.mode == "both" else [args.mode]
    layouts = ["full", "small"] if args.layout == "both" else [args.layout]
    warnings = []
    for layout in layouts:
        results = {mode: run_mode(layout, mode, seeds) for mode in modes}

        # Same seeds = same days: routing (D17) does not depend on the policy.
        # Only when every day finished: a cut day leaves boxes on the way.
        finished = all(r["episodes_truncated"] == 0 for r in results.values())
        if len(results) == 2 and finished:
            for key in ("boxes_direct_to_door", "boxes_stored"):
                if results["rl"][key] != results["rule"][key]:
                    print(f"\nCOUNTERS DISAGREE ({layout}): {key} rl {results['rl'][key]}, "
                          f"rule {results['rule'][key]} (same days, must be equal)")
                    sys.exit(1)
        if layout == "small":
            for mode, r in results.items():
                if r["seconds_all_slots_full"] == 0:
                    warnings.append(f"small layout, mode {mode}: shelves never full, "
                                    "full-shelf code not tested")

    if not args.no_render_check:
        print()
        render_check(args.first_seed)
    print("\nALL INVARIANTS HELD")
    for w in warnings:
        print(f"WARNING: {w}")


if __name__ == "__main__":
    main()
