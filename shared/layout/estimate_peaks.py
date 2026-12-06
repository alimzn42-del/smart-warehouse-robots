"""Estimates peak boxes on shelves and at the delivery door, to size layout_spec.yaml.

Idealised model: robots move boxes instantly (no travel, no waiting for a robot).
Routing follows data_contract.md section 8.1, handover section 8.2:
- box_arrived: to the door if its customer_arrived came earlier in the list, else to a shelf;
- customer_arrived: all stored boxes of that order go to the door;
- an order leaves the door when its customer arrived, order_completed is revealed
  and all its boxes are at the door.
Real robots add travel and waiting time, so real peaks are likely higher.

Run from the repo root:
  python3 shared/layout/estimate_peaks.py --seeds 0-999 --set 'late_wait_s=[60,3600]'
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.order_generator.generator import generate  # noqa: E402


def peaks(scenario):
    arrived, completed = set(), set()
    total, shelf, door = {}, {}, {}
    peak_shelf = peak_door = 0
    for event in scenario["events"]:
        data = event["data"]
        oid = data["order_id"]
        kind = event["type"]
        if kind == "box_arrived":
            target = door if oid in arrived else shelf
            target[oid] = target.get(oid, 0) + 1
        elif kind == "customer_arrived":
            arrived.add(oid)
            door[oid] = door.get(oid, 0) + shelf.pop(oid, 0)
        elif kind == "order_completed":
            completed.add(oid)
            total[oid] = data["total_boxes"]
        if oid in arrived and oid in completed and door.get(oid, 0) == total[oid]:
            door.pop(oid)
        peak_shelf = max(peak_shelf, sum(shelf.values()))
        peak_door = max(peak_door, sum(door.values()))
    return peak_shelf, peak_door


def parse_seeds(text):
    low, _, high = text.partition("-")
    return range(int(low), int(high or low) + 1)


def describe(name, values):
    values = sorted(values)
    p90 = values[int(0.9 * (len(values) - 1))]
    print(f"{name}: mean {statistics.mean(values):.1f}, median {statistics.median(values)}, "
          f"p90 {p90}, max {values[-1]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", default="0-99", help="range, e.g. 0-99")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="generator setting override, value is JSON")
    args = parser.parse_args()
    settings = {}
    for item in args.set:
        key, _, value = item.partition("=")
        settings[key] = json.loads(value)

    seeds = parse_seeds(args.seeds)
    results = [peaks(generate(seed, settings or None)) for seed in seeds]
    print(f"seeds {seeds.start}-{seeds.stop - 1} ({len(seeds)} runs), settings {settings or 'defaults'}")
    describe("peak boxes on shelves", [s for s, _ in results])
    describe("peak boxes at door   ", [d for _, d in results])


if __name__ == "__main__":
    main()
