"""Record the reference run of grid env v2, before the B13 metrics changes.

Run once from the repo root, on the unchanged env:
    python -m ai.tests.make_env_v2_reference
"""
import json
from pathlib import Path
import argparse
import numpy as np

from ai.envs.warehouse_env_v2 import WarehouseEnvV2

SEEDS = (0, 1, 2)
REFERENCE_PATH = Path(__file__).resolve().parent / "data" / "env_v2_reference.json"


def first_allowed_action(info):
    """Fixed, simple choice: the lowest allowed action number."""
    return int(np.flatnonzero(info["action_mask"])[0])


def record_episode(seed):
    """Run one full day with first_allowed_action; return one record per step."""
    env = WarehouseEnvV2()
    _, info = env.reset(seed=seed)
    steps = []
    done = False
    while not done:
        action = first_allowed_action(info)
        _, reward, terminated, truncated, info = env.step(action)
        steps.append({
            "action": action,
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "time_s": int(info["time_s"]),
        })
        done = terminated or truncated
    return steps


def main():
    parser = argparse.ArgumentParser(description="Record the env v2 reference run")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing reference (only on the unchanged env)")
    args = parser.parse_args()
    if REFERENCE_PATH.exists() and not args.force:
        raise SystemExit(f"{REFERENCE_PATH} already exists. The reference must come from "
                         "the env before the B13 changes; use --force only if you know why.")

    reference = {str(seed): record_episode(seed) for seed in SEEDS}
    REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REFERENCE_PATH, "w", encoding="utf-8") as f:
        json.dump(reference, f, indent=1)
    for seed, steps in reference.items():
        end = "terminated" if steps[-1]["terminated"] else "truncated"
        total = sum(s["reward"] for s in steps)
        print(f"seed {seed}: {len(steps)} steps, total reward {total:.2f}, end {end}")
    print(f"saved {REFERENCE_PATH}")


if __name__ == "__main__":
    main()
