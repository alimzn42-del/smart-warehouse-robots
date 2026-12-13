"""Episode metrics for grid env v2 and v3 (task B13).

Turns the raw records of one day (info["episode_records"], written by the env
at the last step) into one row of numbers. The same function serves the rule
baseline and the RL agent, so both are measured the same way.
Unfinished work counts until the end of the day and is also counted apart.
"""
import csv
from pathlib import Path

COLUMNS = [
    "player", "seed", "end", "total_reward", "end_time_s",
    "orders_total", "orders_not_delivered",
    "storage_time_mean_s", "storage_time_max_s", "boxes_not_stored", "boxes_direct",
    "prep_time_mean_s", "prep_time_max_s",
    "distance_cells", "robot_wait_s",
    "backlog_mean", "backlog_max",
]


def _mean(values):
    return round(sum(values) / len(values), 2) if values else None


def episode_metrics(records, player, seed, total_reward, terminated):
    end_s = records["end_time_s"]

    shelf = [b for b in records["boxes"] if b["route"] == "shelf"]
    storage = [(b["stored_s"] if b["stored_s"] is not None else end_s) - b["arrived_s"]
               for b in shelf]

    waited = [o for o in records["orders"] if o["customer_s"] is not None]
    prep = [(o["delivered_s"] if o["delivered_s"] is not None else end_s) - o["customer_s"]
            for o in waited]

    return {
        "player": player,
        "seed": seed,
        "end": "terminated" if terminated else "truncated",
        "total_reward": round(total_reward, 2),
        "end_time_s": end_s,
        "orders_total": len(records["orders"]),
        "orders_not_delivered": sum(o["delivered_s"] is None for o in records["orders"]),
        "storage_time_mean_s": _mean(storage),
        "storage_time_max_s": round(max(storage), 2) if storage else None,
        "boxes_not_stored": sum(b["stored_s"] is None for b in shelf),
        "boxes_direct": sum(b["route"] == "door" for b in records["boxes"]),
        "prep_time_mean_s": _mean(prep),
        "prep_time_max_s": round(max(prep), 2) if prep else None,
        "distance_cells": sum(records["robot_distance"]),
        "robot_wait_s": sum(records["robot_wait_s"]),
        "backlog_mean": round(records["backlog_sum"] / records["seconds"], 3)
                        if records["seconds"] else 0.0,
        "backlog_max": records["backlog_max"],
    }


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)