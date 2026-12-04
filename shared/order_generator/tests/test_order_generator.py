"""Tests for the order generator and its validator. Plain Python, no extra packages.

Run from the repo root:
    python3 shared/order_generator/tests/test_order_generator.py

Part 1: the valid example passes, and each of the 24 rules is seen failing
        when the example is broken in exactly that way.
Part 2: the generator is reproducible, valid for many seeds, and its settings behave.
"""
import copy
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)

from generator import generate, save_scenario, summary          # noqa: E402
from validator import load_scenario, validate                   # noqa: E402

EXAMPLE = os.path.join(PKG, "examples", "valid_example.json")

results = []


def check(name, condition, detail=""):
    results.append(condition)
    print(("PASS  " if condition else "FAIL  ") + name + ("" if condition else f"   {detail}"))


# ---------- Part 1: one break per rule ----------
# events of the example: [0] order_placed, [1] box 1 (6), [2] box 2 (2),
#                        [3] order_completed, [4] customer_arrived

def m01(s): del s["seed"]
def m02(s): s["contract_version"] = "9.9"
def m03(s): s["generator"]["name"] = ""
def m04(s): s["seed"] = -1
def m05(s): s["box_capacity"] = 0
def m06(s): s["periods"][0]["start_time_s"] = 5.0
def m07(s): s["customers"] = {}
def m08(s): s["events"][0]["data"]["pickup_time_s"] = float("inf")
def m09(s): s["customers"][0]["customer_id"] = 0
def m10(s): s["events"][1]["time_s"] = -1.0
def m11(s): s["events"][1]["type"] = "nonsense"
def m12(s): s["events"][0]["data"]["order_id"] = 0
def m13(s): s["events"][0]["data"]["customer_id"] = 999
def m14(s): s["events"][0]["data"]["color_lab"] = [150.0, 0.0, 0.0]
def m15(s): s["events"][0]["data"]["containers_requested"] = 0
def m16(s): s["events"][0]["data"]["pickup_time_s"] = -5.0
def m17(s): s["events"][1]["data"]["order_id"] = 99
def m18(s): s["events"][1]["data"]["box_index"] = 2
def m19(s): s["events"][1]["data"]["containers"] = 7
def m20(s): s["events"][1]["data"]["containers"] = 5
def m21(s): s["events"][3]["data"]["total_boxes"] = 3
def m22(s): s["events"][3]["data"]["containers_filled"] = 7
def m23(s): s["events"].append(copy.deepcopy(s["events"][4]))
def m24(s): del s["events"][4]
def m06b(s):
    # Rule 6 sub-check: start times must strictly increase.
    # Some examples have only one period; add a second before breaking the ordering.
    while len(s["periods"]) < 2:
        s["periods"].append({"name": "peak", "start_time_s": 999.0})
    s["periods"][1]["start_time_s"] = s["periods"][0]["start_time_s"]
def m10b(s): s["events"][2]["time_s"] = s["events"][1]["time_s"] - 10
def m18b(s): s["events"][2]["data"]["box_index"] = 1
def m21b(s):
    # Rule 21 sub-check: a box_arrived positioned after its order_completed.
    # Read the real order_id from the example instead of hardcoding 1.
    oid = next((ev["data"]["order_id"] for ev in s["events"]
                if ev["type"] == "order_completed"), None)
    if oid is None:
        return
    s["events"].append({
        "time_s": s["events"][-1]["time_s"] + 1,
        "type": "box_arrived",
        "data": {"order_id": oid, "box_index": 3, "containers": 1},
    })
def m23b(s): s["events"].insert(0, {
    "time_s": 0.0, "type": "customer_arrived", "data": {"order_id": 1},
})    


MUTATIONS = [(1, m01), (2, m02), (3, m03), (4, m04), (5, m05), (6, m06), (7, m07),
             (8, m08), (9, m09), (10, m10), (11, m11), (12, m12), (13, m13), (14, m14),
             (15, m15), (16, m16), (17, m17), (18, m18), (19, m19), (20, m20),
             (21, m21), (22, m22), (23, m23), (24, m24),
             (6, m06b), (10, m10b), (18, m18b), (21, m21b), (23, m23b)]


def test_part1():
    print("--- Part 1: validator ---")
    base = load_scenario(EXAMPLE)
    problems = validate(base)
    check("valid example passes", problems == [], problems)

    for number, mutate in MUTATIONS:
        s = copy.deepcopy(base)
        mutate(s)
        found = [p for p in validate(s) if p.startswith(f"rule {number}:")]
        check(f"rule {number:2d} is reported when broken ({mutate.__name__})", bool(found),
              "validator did not report this rule")

    # true/false must never count as numbers (rule 8 text, enforced inside rules 4 and 5)
    s = copy.deepcopy(base)
    s["box_capacity"] = True
    check("true is rejected as box_capacity",
          any(p.startswith("rule 5:") for p in validate(s)))
    s = copy.deepcopy(base)
    s["seed"] = False
    check("false is rejected as seed",
          any(p.startswith("rule 4:") for p in validate(s)))


# ---------- Part 2: the generator ----------

def test_part2():
    print("--- Part 2: generator ---")

    a, b = generate(42), generate(42)
    check("same seed gives the same scenario", a == b)
    check("different seeds give different scenarios", generate(42) != generate(7))

    bad = []
    for seed in range(200):
        try:
            generate(seed)            # generate() validates before returning
        except ValueError as e:
            bad.append((seed, str(e)[:120]))
    check("200 seeds all give valid scenarios", not bad, bad[:3])

    s = generate(3)
    cfg = s["generator"]["settings"]
    check("box_capacity in the scenario equals the setting", s["box_capacity"] == cfg["box_capacity"])
    check("all settings are written into generator.settings",
          set(cfg) == set(generate(3, {})["generator"]["settings"]))

    changed = generate(3, {"box_capacity": 4})
    check("a changed box_capacity is used everywhere",
          changed["box_capacity"] == 4 and validate(changed) == [])

    orders = waiting = 0
    for seed in range(5):
        o, _, w = summary(generate(seed, {"early_customer_share": 0.0}))
        orders += o
        waiting += w
    check("early_customer_share 0 -> nobody waits before the first box", orders > 0 and waiting == 0,
          (orders, waiting))

    orders = waiting = 0
    for seed in range(5):
        o, _, w = summary(generate(seed, {"early_customer_share": 1.0}))
        orders += o
        waiting += w
    check("early_customer_share 1 -> everybody waits before the first box",
          orders > 0 and waiting == orders, (orders, waiting))

    for name, bad_settings in [("share above 1", {"early_customer_share": 2}),
                               ("unknown setting", {"nonsense": 1}),
                               ("empty container range", {"min_containers": 5, "max_containers": 2})]:
        try:
            generate(1, bad_settings)
            check(f"bad setting rejected ({name})", False, "no error raised")
        except ValueError:
            check(f"bad setting rejected ({name})", True)

    with tempfile.TemporaryDirectory() as folder:
        path = save_scenario(generate(5), folder, "test")
        check("file is named scenario_<name>_seed<N>.json",
              os.path.basename(path) == "scenario_test_seed5.json", os.path.basename(path))
        check("saved file validates after loading", validate(load_scenario(path)) == [])


def test_example_has_contract_shape():
    """Guard: the example must keep the §10 structure (fields match contract)."""
    import json
    with open(EXAMPLE, encoding="utf-8") as f:
        ex = json.load(f)
    required = {"contract_version", "generator", "seed", "box_capacity",
                "periods", "customers", "events"}
    check("example has all top-level fields", required <= set(ex), sorted(required - set(ex)))
    check("example validates", validate(ex) == [], validate(ex))


if __name__ == "__main__":
    test_part1()
    test_part2()
    test_example_has_contract_shape()
    failed = results.count(False)
    print(f"\n{len(results) - failed} of {len(results)} checks passed")
    sys.exit(1 if failed else 0)
