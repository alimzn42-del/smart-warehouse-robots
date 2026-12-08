"""Generator-link check (task B10): the grid envs run correctly with A4's order generator.

For seeds 0-9, three generator settings (default, calm all day, peak all day) and three
envs (v1, v2 rl, v2 rule), a random valid policy plays each generated day twice.
Checks:
    a. validate() passes on every generated scenario
    b. every episode ends (terminated or truncated), no crash, no hang
    c. same seed -> same episode (hash of actions, rewards, observations, info)
    d. D17: every box goes to the door or to a shelf as the event order says
    e. box counts at episode end add up to the number of boxes in the scenario
    f. the env does not modify the scenario

Any failure prints check, env, setting, seed and order/box, and the script exits with 1.

Run from the repo root:
    python -m ai.tests.test_generator_link
or with pytest:
    pytest ai/tests/test_generator_link.py
The per-episode time limit uses signal.alarm, so it needs Linux or macOS.
"""
import copy
import hashlib
import json
import signal
import sys
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from ai.envs.warehouse_env import WarehouseEnv
from ai.envs.warehouse_env_v2 import DEFAULT_CONFIG_PATH as V2_CONFIG_PATH
from ai.envs.warehouse_env_v2 import WarehouseEnvV2
from shared.order_generator import generate, validate
from shared.order_generator.generator import DEFAULT_SETTINGS

SEEDS = range(10)
# Rates come from the generator defaults, never typed here.
SETTINGS = {
    "default": {},                                                   # calm, then peak
    "calm": {"peak_orders_per_hour": DEFAULT_SETTINGS["calm_orders_per_hour"]},
    "peak": {"calm_orders_per_hour": DEFAULT_SETTINGS["peak_orders_per_hour"]},
}
EPISODE_TIME_LIMIT_S = 60       # wall-clock seconds; one episode takes well under 1 s
MAX_PRINTED_FAILURES = 40


# ----------------------------------------------------------------------------------------
# Envs that record every box
# ----------------------------------------------------------------------------------------
def recording(env_class):
    """Subclass `env_class` so that it keeps every box it creates.

    Input: WarehouseEnv or WarehouseEnvV2. Output: a subclass with `seen_boxes`, a list of
    the env's box dicts in reveal order, each with an extra key `event_index` (its position
    in the scenario event list). Not named `all_boxes`: env v2 keeps its own list (B13).
    Why: a box leaves env.pickup_queue when a robot picks it up, and a delivered box is
    referenced nowhere, so the env alone cannot show every box at episode end.
    It reads env internals: `events`, `next_event`, `pickup_queue` and `_reveal_events`,
    which is the only place where boxes are created and routed (D17).
    """
    class Recording(env_class):
        def _start_day(self, scenario):
            self.seen_boxes = []
            return super()._start_day(scenario)

        def _reveal_events(self):
            first = self.next_event
            super()._reveal_events()
            for i in range(first, self.next_event):
                event = self.events[i]
                if event["type"] != "box_arrived":
                    continue
                key = (event["data"]["order_id"], event["data"]["box_index"])
                # Just revealed, so the box is still at the pickup point.
                box = next(b for b in self.pickup_queue
                           if (b["order_id"], b["box_index"]) == key)
                box["event_index"] = i
                self.seen_boxes.append(box)

    Recording.__name__ = f"Recording{env_class.__name__}"
    return Recording


RecordingV1 = recording(WarehouseEnv)
RecordingV2 = recording(WarehouseEnvV2)


def v2_rule_config(folder):
    """Write env_v2.yaml with retrieval_policy "rule" into `folder`; return its path."""
    with open(V2_CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["retrieval_policy"] = "rule"
    path = Path(folder) / "env_v2_rule.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def env_makers(folder):
    """Return {env name: function that builds a fresh recording env}.

    Input: a folder for the v2 rule config file. Output: dict for v1, v2-rl, v2-rule.
    """
    rule_path = v2_rule_config(folder)
    return {
        "v1": RecordingV1,
        "v2-rl": RecordingV2,
        "v2-rule": lambda: RecordingV2(config_path=rule_path),
    }


# ----------------------------------------------------------------------------------------
# One episode
# ----------------------------------------------------------------------------------------
class EpisodeTimeout(Exception):
    """Raised by the alarm when an episode runs longer than EPISODE_TIME_LIMIT_S."""


def _on_alarm(signum, frame):
    raise EpisodeTimeout(f"episode ran longer than {EPISODE_TIME_LIMIT_S} s")


def _info_text(info):
    """info dict -> stable JSON text (numpy arrays as lists), for the episode hash."""
    return json.dumps({k: v.tolist() if isinstance(v, np.ndarray) else v
                       for k, v in info.items()}, sort_keys=True)


def play_episode(env, scenario, seed):
    """Play one day with a random valid policy.

    Inputs: a fresh env, the scenario to replay, the seed of env.reset and of the policy.
    Output: (hash, end). hash covers every action, reward, observation and info;
    end is "terminated", "truncated" or "not ended".
    """
    rng = np.random.default_rng(seed)
    digest = hashlib.sha256()
    obs, info = env.reset(seed=seed, options={"scenario": scenario})
    digest.update(obs.tobytes() + _info_text(info).encode())
    terminated = truncated = False
    while not (terminated or truncated):
        action = int(rng.choice(np.flatnonzero(info["action_mask"])))
        obs, reward, terminated, truncated, info = env.step(action)
        digest.update(f"{action} {reward!r} {terminated} {truncated}".encode())
        digest.update(obs.tobytes() + _info_text(info).encode())
    end = "terminated" if terminated else "truncated" if truncated else "not ended"
    return digest.hexdigest(), end


def run_episode(make_env, scenario, seed):
    """Build a fresh env and play one episode on a private copy of `scenario`.

    Inputs: env maker, scenario, seed. Output: dict with env, scenario (the copy the env
    received), hash, end, and error (None, or the crash/timeout text).
    """
    run = {"env": None, "scenario": copy.deepcopy(scenario), "hash": None, "end": None,
           "error": None}
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(EPISODE_TIME_LIMIT_S)
    try:
        run["env"] = make_env()
        run["hash"], run["end"] = play_episode(run["env"], run["scenario"], seed)
    except EpisodeTimeout as e:
        run["error"] = f"HANG: {e}"
    except Exception as e:                       # any crash is a failure of check b
        where = traceback.extract_tb(e.__traceback__)[-1]
        run["error"] = (f"CRASH: {type(e).__name__}: {e} "
                        f"({Path(where.filename).name}:{where.lineno})")
    finally:
        signal.alarm(0)
    return run


# ----------------------------------------------------------------------------------------
# Checks: each returns a list of problem texts (empty = pass)
# ----------------------------------------------------------------------------------------
def check_a_validate(settings, seed):
    """Check a: generate(seed, settings) works and validate() finds no problem.

    Inputs: generator settings overrides, seed. Output: (scenario or None, problems).
    """
    try:
        scenario = generate(seed, settings)
    except ValueError as e:
        return None, [f"generate raised: {e}"]
    return scenario, [f"validate: {p}" for p in validate(scenario)]


def check_b_episode_ends(run):
    """Check b: the episode ended (terminated or truncated) with no crash and no hang.

    Input: a run from run_episode. Output: problems.
    """
    if run["error"]:
        return [run["error"]]
    if run["end"] not in ("terminated", "truncated"):
        return [f"episode ended as {run['end']!r}"]
    return []


def check_c_same_episode(run_1, run_2):
    """Check c: two runs with the same seed give the same episode hash.

    Inputs: two runs of the same env, scenario and seed. Output: problems.
    """
    if run_1["hash"] != run_2["hash"]:
        return [f"same seed, different episodes: {run_1['hash'][:12]} != "
                f"{run_2['hash'][:12]}"]
    return []


def check_d_routing(run):
    """Check d (D17, contract 8.1): every box is routed as the event order says.

    Input: a finished run. Output: problems.
    Rule: a box goes to the door if its order's customer_arrived is earlier in the event
    list than its box_arrived, otherwise to a shelf.
    Reads box internals: `route` (the env's routing choice) and `slot`, to check that the
    route was followed: a door box never gets a slot; a shelf box has one once it has left
    the pickup point (`state` != "queue").
    """
    events = run["scenario"]["events"]
    customer_index = {e["data"]["order_id"]: i for i, e in enumerate(events)
                      if e["type"] == "customer_arrived"}
    problems = []
    for box in run["env"].seen_boxes:
        i, j = box["event_index"], customer_index[box["order_id"]]
        expected = "door" if j < i else "shelf"
        name = f"order {box['order_id']} box {box['box_index']}"
        if box["route"] != expected:
            problems.append(f"{name}: route {box['route']}, event order says {expected} "
                            f"(customer_arrived is event {j}, box_arrived is event {i})")
        elif expected == "door" and box["slot"] is not None:
            problems.append(f"{name}: door box was given slot {box['slot']}")
        elif expected == "shelf" and box["state"] != "queue" and box["slot"] is None:
            problems.append(f"{name}: shelf box left the pickup point without a slot")
    return problems


def count_boxes(env, scenario):
    """Sort every box of the scenario into one category at episode end.

    Inputs: a finished recording env and its scenario. Output: Counter with keys delivered,
    at_door (not handed over yet), stored, carried, at_pickup, not_arrived, other.
    Reads env internals: box `state`, `orders[id]["delivered"]`, and `next_event` (events
    from there on were never revealed, so their boxes have not arrived).
    """
    states = {"stored": "stored", "carried": "carried", "queue": "at_pickup"}
    counts = Counter()
    for box in env.seen_boxes:
        if box["state"] == "at_door":
            delivered = env.orders[box["order_id"]]["delivered"]
            counts["delivered" if delivered else "at_door"] += 1
        else:
            counts[states.get(box["state"], "other")] += 1
    counts["not_arrived"] += sum(1 for e in scenario["events"][env.next_event:]
                                 if e["type"] == "box_arrived")
    return counts


def check_e_box_counts(run):
    """Check e: no box disappears; the counts add up and agree with the env's own state.

    Input: a finished run. Output: problems.
    Reads env internals to compare with: `pickup_queue` (boxes at the pickup point),
    `slot_box` (boxes on slot levels), and per order `at_door`, `delivered`, `total_boxes`.
    """
    env, scenario = run["env"], run["scenario"]
    total = sum(1 for e in scenario["events"] if e["type"] == "box_arrived")
    counts = count_boxes(env, scenario)
    problems = []
    if sum(counts.values()) != total or counts["other"]:
        problems.append(f"box counts {dict(counts)} do not add up to {total} boxes")
    if counts["at_pickup"] != len(env.pickup_queue):
        problems.append(f"{counts['at_pickup']} boxes at pickup, env.pickup_queue has "
                        f"{len(env.pickup_queue)}")
    on_slots = sum(1 for b in env.slot_box if b is not None and b["state"] == "stored")
    if counts["stored"] != on_slots:
        problems.append(f"{counts['stored']} boxes stored, env.slot_box holds {on_slots}")
    for order_id, order in env.orders.items():
        at_door = sum(1 for b in env.seen_boxes
                      if b["order_id"] == order_id and b["state"] == "at_door")
        if at_door != order["at_door"]:
            problems.append(f"order {order_id}: {at_door} boxes at the door, env counts "
                            f"{order['at_door']}")
        if order["delivered"] and at_door != order["total_boxes"]:
            problems.append(f"order {order_id}: delivered with {at_door} of "
                            f"{order['total_boxes']} boxes at the door")
    return problems


def check_f_scenario_unchanged(run, original_text):
    """Check f: the scenario the env received is unchanged after the episode.

    Inputs: a finished run, JSON text of the scenario before the run. Output: problems.
    """
    if json.dumps(run["scenario"], sort_keys=True) != original_text:
        return ["the env modified the scenario"]
    return []


# ----------------------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------------------
def run_all():
    """Run every check on every seed, setting and env; print results.

    Output: list of failures, each (check, env, setting, seed, problem text).
    """
    failures = []

    def fail(check, env_name, setting, seed, problems):
        for problem in problems:
            failures.append((check, env_name, setting, seed, problem))
            if len(failures) <= MAX_PRINTED_FAILURES:
                print(f"FAIL {check} | env={env_name} | setting={setting} | seed={seed} | "
                      f"{problem}")

    with tempfile.TemporaryDirectory() as folder:
        makers = env_makers(folder)
        summary = {}
        for setting, overrides in SETTINGS.items():
            for seed in SEEDS:
                scenario, problems = check_a_validate(overrides, seed)
                fail("a", "-", setting, seed, problems)
                if problems:
                    continue
                original_text = json.dumps(scenario, sort_keys=True)
                for env_name, make_env in makers.items():
                    run_1 = run_episode(make_env, scenario, seed)
                    run_2 = run_episode(make_env, scenario, seed)
                    problems_b = check_b_episode_ends(run_1) + check_b_episode_ends(run_2)
                    fail("b", env_name, setting, seed, problems_b)
                    if problems_b:
                        continue
                    fail("c", env_name, setting, seed, check_c_same_episode(run_1, run_2))
                    fail("d", env_name, setting, seed, check_d_routing(run_1))
                    fail("e", env_name, setting, seed, check_e_box_counts(run_1))
                    fail("f", env_name, setting, seed,
                         check_f_scenario_unchanged(run_1, original_text))
                    row = summary.setdefault((env_name, setting), Counter())
                    row.update(count_boxes(run_1["env"], run_1["scenario"]))
                    row["episodes"] += 1
                    row[run_1["end"]] += 1

    if len(failures) > MAX_PRINTED_FAILURES:
        print(f"... {len(failures) - MAX_PRINTED_FAILURES} more failures not printed")
    print("\nenv      setting  episodes term trunc | boxes: delivered at_door stored "
          "carried at_pickup not_arrived")
    for (env_name, setting), c in summary.items():
        print(f"{env_name:8s} {setting:8s} {c['episodes']:8d} {c['terminated']:4d} "
              f"{c['truncated']:5d} | {c['delivered']:16d} {c['at_door']:7d} "
              f"{c['stored']:6d} {c['carried']:7d} {c['at_pickup']:9d} {c['not_arrived']:11d}")
    per_check = Counter(f[0] for f in failures)
    print("\nfailures per check: "
          + ", ".join(f"{check}={per_check[check]}" for check in "abcdef"))
    return failures


def test_generator_link():
    """pytest entry point: fails if any check fails."""
    assert not run_all(), "generator-link checks failed (see FAIL lines above)"


if __name__ == "__main__":
    start = time.time()
    failures = run_all()
    print(f"run time {time.time() - start:.1f} s")
    if failures:
        print(f"GENERATOR-LINK CHECKS FAILED: {len(failures)} problems")
        sys.exit(1)
    print("ALL GENERATOR-LINK CHECKS PASSED")
