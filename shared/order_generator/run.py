"""One command: generate scenarios, save them, and validate every saved file.

Examples (from the repo root):
    python3 shared/order_generator/run.py 42
    python3 shared/order_generator/run.py 0-9 --name batch
    python3 shared/order_generator/run.py 42 --out ~/my_scenarios
    python3 shared/order_generator/run.py 42 --set early_customer_share=0.5

Files are saved as scenario_<name>_seed<N>.json (data_contract.md, section 4).
The default output folder is outside the repo, so generated files are never committed.
"""
import argparse
import json
import os
import sys

try:
    from .generator import generate, save_scenario, summary
    from .validator import load_scenario, validate
except ImportError:
    from generator import generate, save_scenario, summary
    from validator import load_scenario, validate


def parse_seeds(text):
    """'42' -> [42];  '0-9' -> 0..9;  '1,5,9' -> [1, 5, 9];  '0-4,10' also works."""
    seeds = []
    for part in text.split(","):
        if "-" in part:
            low, high = (int(x) for x in part.split("-", 1))
            if low > high:
                raise ValueError(f"bad seed range {part!r}")
            seeds.extend(range(low, high + 1))
        else:
            seeds.append(int(part))
    if not seeds or any(s < 0 for s in seeds):
        raise ValueError("seeds must be ints >= 0")
    return seeds


def parse_settings(items):
    """['early_customer_share=0.5'] -> {'early_customer_share': 0.5}. Values are JSON."""
    settings = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--set needs KEY=VALUE, got {item!r}")
        settings[key] = json.loads(value)
    return settings


def main():
    parser = argparse.ArgumentParser(
        description="Generate scenarios and validate them against data_contract.md.")
    parser.add_argument("seeds", help="a seed (42), a range (0-9) or a list (1,5,9)")
    parser.add_argument("--out", default=os.path.expanduser("~/scenarios"),
                        help="output folder (default: ~/scenarios)")
    parser.add_argument("--name", default="default", help="name in the file name")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a generator setting, e.g. early_customer_share=0.5")
    args = parser.parse_args()

    try:
        seeds = parse_seeds(args.seeds)
        settings = parse_settings(args.set)
    except ValueError as e:
        print(f"error: {e}")
        return 2

    out_dir = os.path.expanduser(args.out)
    failed = 0
    for seed in seeds:
        try:
            scenario = generate(seed, settings or None)
            path = save_scenario(scenario, out_dir, args.name)
            problems = validate(load_scenario(path))      # check the saved file itself
        except (ValueError, OSError) as e:
            print(f"seed {seed}: FAILED - {e}")
            failed += 1
            continue
        if problems:
            print(f"seed {seed}: INVALID saved file {path}")
            for p in problems[:10]:
                print("   -", p)
            failed += 1
            continue
        orders, boxes, waiting = summary(scenario)
        print(f"seed {seed}: OK  orders {orders}, boxes {boxes}, "
              f"customer before first box {waiting}  -> {path}")

    if failed:
        print(f"{failed} of {len(seeds)} scenario(s) failed")
        return 1
    print(f"{len(seeds)} scenario(s) generated and validated in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
