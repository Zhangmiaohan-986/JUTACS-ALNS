#!/usr/bin/env python3
"""Generate 220-kV hierarchical corridor inspection instances and export summary metadata.

Example:
    python scripts/generate_instances.py --scales small medium large --seeds 42 43 44 45 46
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from configs.scale_configs import DEFAULT_INSTANCE_SEEDS, get_scale_config
from env.jutacs_env import JUTACSEnv


def inspect_instance(scale: str, seed: int) -> dict:
    env_cfg, _ = get_scale_config(scale)
    env = JUTACSEnv(env_cfg)
    env.reset(seed=seed)
    n_tasks = int(env.N)
    # POINT tasks have identical entry/exit coordinates; LINE tasks traverse a span segment.
    seg_len = np.linalg.norm(env.tasks_info[:, 3:6] - env.tasks_info[:, 0:3], axis=1)
    n_point = int((seg_len < 1e-6).sum())
    n_line = int((seg_len >= 1e-6).sum())
    graph = env.planner.G
    return {
        "scale": scale,
        "seed": int(seed),
        "num_tasks": n_tasks,
        "num_line_tasks": n_line,
        "num_point_tasks": n_point,
        "num_uavs": int(env.K),
        "num_stations": int(env.M),
        "station_capacity": int(env_cfg["STATION_CAPACITY"]),
        "corridor_nodes": int(graph.number_of_nodes()),
        "corridor_edges": int(graph.number_of_edges()),
        "horizon_s": float(env_cfg["MAX_EPISODE_TIME"]),
        "battery_max": float(env_cfg["MAX_BATTERY"]),
        "headway_s": float(env_cfg["CBS_HEADWAY"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 220-kV JUTACS corridor instances.")
    parser.add_argument("--scales", nargs="+", default=["small", "medium", "large"],
                        choices=["small", "medium", "large", "xlarge"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_INSTANCE_SEEDS))
    parser.add_argument("--output", type=str, default="", help="Optional path to save metadata CSV/JSON.")
    args = parser.parse_args()

    records = []
    for scale in args.scales:
        for seed in args.seeds:
            rec = inspect_instance(scale, seed)
            records.append(rec)
            print(
                f"[{rec['scale']:<6s} seed={rec['seed']}] "
                f"tasks={rec['num_tasks']} (LINE={rec['num_line_tasks']}, POINT={rec['num_point_tasks']}), "
                f"UAVs={rec['num_uavs']}, stations={rec['num_stations']}, "
                f"graph=({rec['corridor_nodes']} nodes, {rec['corridor_edges']} edges)"
            )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".json":
            out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        else:
            with out_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
                writer.writeheader()
                writer.writerows(records)
        print(f"Saved instance metadata to {out_path}")


if __name__ == "__main__":
    main()
