"""Tests for the order generator and its validator."""
import copy
import os
import sys
import tempfile

# Find the repo root (3 levels up from tests/)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)

from shared.order_generator import generate, save_scenario, summary
from shared.order_generator import load_scenario, validate

EXAMPLE = os.path.join(
    ROOT, "shared", "order_generator", "examples", "valid_example.json"
)


def check(name, condition, detail=""):
    if not condition:
        print(f"FAIL  {name}   {detail}")
        raise AssertionError(f"{name} failed: {detail}")
    else:
        print(f"PASS  {name}")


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
    while len(s["periods"]) < 2:
        s["periods"].append({"name": "peak", "start_time_s": 999.0})
    s["periods"][1]["start_time_s"] = s["periods"][0]["start_time_s"]

def m10b(s): s["events"][2]["time_s"] = s["events"][1]["time_s"] - 10

def m18b(s): s["events"][2]["data"]["box_index"] = 1

def m21b(s):
    # Rule 21: box after order_completed. Move last box to the end.
    oid = next(
        ev["data"]["order_id"]
        for ev in s["events"]
        if ev["type"] == "order_completed"
    )
    box_idx = max(
        i for i, ev in enumerate(s["events"])
        if ev["type"] == "box_arrived" and ev["data"]["order_id"] == oid
    )
    box = s["events"].pop(box_idx)
    box["time_s"] = s["events"][-1]["time_s"] + 1.0
    s["events"].append(box)

def m23b(s):
    # Rule 23: customer_arrived before order_placed. Move customer to start.
    arr_idx = next(
        i for i, ev in enumerate(s["events"])
        if ev["type"] == "customer_arrived"
    )
    ev = s["events"].pop(arr_idx)
    ev["time_s"] = 0.0
    s["events"].insert(0, ev)
    s["events"][0]["time_s"] = s["events"][1]["time_s"]

MUTATIONS = [
    (1, m01), (2, m02), (3, m03), (4, m04), (5, m05), (6, m06), (7, m07),
    (8, m08), (9, m09), (10, m10), (11, m11), (12, m12), (13, m13), (14, m14),
    (15, m15), (16, m16), (17, m17), (18, m18), (19, m19), (20, m20),
    (21, m21), (22, m22), (23, m23), (24, m24),
    (6, m06b), (10, m10b), (18, m18b), (21, m21b), (23, m23b)
]


def test_part1():
    print("--- Part 1: validator ---")
    base = load_scenario(EXAMPLE)
    problems = validate(base)
    check("valid example passes", problems == [], problems)

    for number, mutate in MUTATIONS:
        s = copy.deepcopy(base)
        mutate(s)
        found = [p for p in validate(s) if p.startswith(f"rule {number}:")]
        check(f"rule {number:2d} is reported when broken ({mutate.__name__})",
              bool(found), "validator did not report this rule")

    s = copy.deepcopy(base)
    s["box_capacity"] = True
    check("true is rejected as box_capacity",
          any(p.startswith("rule 5:") for p in validate(s)))
    s = copy.deepcopy(base)
    s["seed"] = False
    check("false is rejected as seed",
          any(p.startswith("rule 4:") for p in validate(s)))


def test_part2():
    print("--- Part 2: generator ---")
    a, b = generate(42), generate(42)
    check("same seed gives the same scenario", a == b)
    check("different seeds give different scenarios", generate(42) != generate(7))

    bad = []
    for seed in range(200):
        try:
            generate(seed)
        except ValueError as e:
            bad.append((seed, str(e)[:120]))
    check("200 seeds all give valid scenarios", not bad, bad[:3])

    s = generate(3)
    cfg = s["generator"]["settings"]
    check("box_capacity in the scenario equals the setting",
          s["box_capacity"] == cfg["box_capacity"])
    check("all settings are written into generator.settings",
          set(cfg) == set(generate(3, {})["generator"]["settings"]))

    changed = generate(3, {"box_capacity": 4})
    check("a changed box_capacity is used everywhere",
          changed["box_capacity"] == 4 and validate(changed) == [])

    orders = waiting = 0
    for seed in range(5):
        o, _, w = summary(generate(seed, {"early_customer_share": 0.0}))
        orders += o; waiting += w
    check("early_customer_share 0 -> nobody waits",
          orders > 0 and waiting == 0, (orders, waiting))

    orders = waiting = 0
    for seed in range(5):
        o, _, w = summary(generate(seed, {"early_customer_share": 1.0}))
        orders += o; waiting += w
    check("early_customer_share 1 -> everybody waits",
          orders > 0 and waiting == orders, (orders, waiting))

    bad_settings_list = [
        ("share above 1", {"early_customer_share": 2}),
        ("unknown setting", {"nonsense": 1}),
        ("empty container range", {"min_containers": 5, "max_containers": 2}),
        ("infinity rate", {"calm_orders_per_hour": float("inf")}),
        ("nan rate", {"calm_orders_per_hour": float("nan")}),
    ]
    for name, bad_settings in bad_settings_list:
        try:
            generate(1, bad_settings)
            check(f"bad setting rejected ({name})", False, "no error raised")
        except ValueError:
            check(f"bad setting rejected ({name})", True)

    with tempfile.TemporaryDirectory() as folder:
        path = save_scenario(generate(5), folder, "test")
        check("file is named scenario_<name>_seed<N>.json",
              os.path.basename(path) == "scenario_test_seed5.json",
              os.path.basename(path))
        check("saved file validates after loading",
              validate(load_scenario(path)) == [])


def test_example_has_contract_shape():
    """Guard: the example must keep the §10 structure."""
    import json
    with open(EXAMPLE, encoding="utf-8") as f:
        ex = json.load(f)
    required = {
        "contract_version", "generator", "seed", "box_capacity",
        "periods", "customers", "events"
    }
    check("example has all top-level fields",
          required <= set(ex), sorted(required - set(ex)))
    check("example validates", validate(ex) == [], validate(ex))


if __name__ == "__main__":
    test_part1()
    test_part2()
    test_example_has_contract_shape()
    print("\nAll checks passed.")
