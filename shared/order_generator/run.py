"""One command: generate scenarios, save them, and validate every saved file."""
import argparse
import json
import os
import sys

from .generator import generate, save_scenario, summary
from .validator import load_scenario, validate


def parse_seeds(text):
    """Parse '42', '0-9', or '1,5,9' into a list of integer seeds ('0-4,10' also works)."""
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
    """Parse ['early_customer_share=0.5'] into {'early_customer_share': 0.5}. Values are JSON."""
    settings = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--set needs KEY=VALUE, got {item!r}")
        settings[key] = json.loads(value)
    return settings


def main():
    parser = argparse.ArgumentParser(
        description="Generate scenarios and validate them against data_contract.md."
    )
    parser.add_argument("seeds", help="a seed (42), a range (0-9) or a list (1,5,9)")
    parser.add_argument("--out", default=os.path.expanduser("~/scenarios"),
                        help="output folder (default: ~/scenarios)")
    parser.add_argument("--name", default="default", help="name in the file name")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a generator setting")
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
