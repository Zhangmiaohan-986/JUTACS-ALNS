#!/usr/bin/env python3
"""Run JUTACS-ALNS with energy-feasible CTD-SIPP+ lower-level execution.

Examples:
    # Quick single-run smoke test on small instance (seed 42, 5 s budget)
    python scripts/run_jutacs_alns.py --scale small --seeds 42 --repeats 1 --time-limit 5

    # Full 50-repeat evaluation on small scale matching Table II (seeds 42-46 x 50)
    python scripts/run_jutacs_alns.py --scale small --seeds 42 43 44 45 46 --repeats 50 --output outputs/small_50.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.scale_configs import (
    DEFAULT_INSTANCE_SEEDS,
    DEFAULT_PRIORITY_SEED,
    DEFAULT_RESERVE_HOVER_S,
    get_scale_config,
    solver_seed_for,
)
from core.ctd_sipp_executor import check_energy_violations, execute_routes
from core.micro_milp_highs import JUTACSALNSSolver
from core.static_evaluator import compute_foj_on_initial_env, compute_replay_cost_terms
from env.jutacs_env import JUTACSEnv


def evaluate_plan(env_cfg: Dict[str, Any], env_seed: int, routes: List[List[int]]) -> Dict[str, Any]:
    """Compute unified static SP-OBJ and realized CTD-SIPP+ execution OBJ."""
    cfg = dict(env_cfg)
    _, feas_bd = compute_foj_on_initial_env(cfg, int(env_seed), routes, start_uav=0, strict_feasible=True)

    env_exec = JUTACSEnv(cfg)
    env_exec.reset(seed=int(env_seed))
    env_exec._last_seed = int(env_seed)
    init_batt = env_exec.uav_battery.copy()
    exec_info = execute_routes(
        env_exec,
        routes,
        seed=int(env_seed),
        mode="recourse",
        planning_priority="default",
        priority_seed=DEFAULT_PRIORITY_SEED,
        reserve_hover_s=DEFAULT_RESERVE_HOVER_S,
    )
    replay = compute_replay_cost_terms(env_exec, exec_info)
    n_viol, e_def = check_energy_violations(env_exec, init_batt)

    return {
        "sp_obj": float(feas_bd["foj_aligned"]),
        "obj": float(replay["FOJ_replay_cost"]),
        "path_cost": float(feas_bd.get("foj_path_cost", feas_bd.get("path_cost", 0.0))),
        "tail_penalty": float(feas_bd.get("foj_tail_penalty", feas_bd.get("tail_penalty", 0.0))),
        "tw_penalty": float(feas_bd.get("foj_tw_penalty", feas_bd.get("tw_penalty", 0.0))),
        "makespan_s": float(exec_info["makespan"]),
        "total_wait_s": float(exec_info["wait_time_sum"]),
        "queue_wait_s": float(exec_info["queue_wait_sum"]),
        "tasks_done": int(exec_info["tasks_done"]),
        "tasks_total": int(exec_info["tasks_total"]),
        "completion_rate": float(exec_info["completion_rate"]),
        "n_missed": int(exec_info["tasks_total"] - exec_info["tasks_done"]),
        "energy_violations": int(n_viol),
        "energy_deficit": float(e_def),
        "n_fallback": int(exec_info["n_fallback"]),
        "conflict_exposure": int(exec_info["conflict_exposure_count"]),
        "station_visits": int(exec_info["station_visits"]),
    }


def run_once(scale: str, env_seed: int, repeat_idx: int, time_limit: float | None = None,
             max_iter: int | None = None) -> Dict[str, Any]:
    env_cfg, alns_cfg = get_scale_config(scale)
    if time_limit is not None:
        alns_cfg["TIME_LIMIT"] = float(time_limit)
    if max_iter is not None:
        alns_cfg["MAX_ITER"] = int(max_iter)

    s_seed = solver_seed_for(env_seed, repeat_idx)
    env = JUTACSEnv(env_cfg)
    env.reset(seed=env_seed)
    env._last_seed = env_seed

    t0 = time.perf_counter()
    solver = JUTACSALNSSolver(env, alns_cfg, seed=s_seed)
    raw = solver.solve(verbose=False)
    metrics = evaluate_plan(env_cfg, env_seed, raw["routes"])
    wall_s = float(time.perf_counter() - t0)

    return {
        "scale": scale,
        "env_seed": int(env_seed),
        "repeat_idx": int(repeat_idx),
        "solver_seed": int(s_seed),
        **metrics,
        "alns_runtime_s": float(raw.get("alns_runtime", wall_s)),
        "total_wall_s": wall_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JUTACS-ALNS with CTD-SIPP+ execution.")
    parser.add_argument("--scale", default="small", choices=["small", "medium", "large", "xlarge"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--time-limit", type=float, default=None, help="Override upper-level ALNS time cap (s).")
    parser.add_argument("--max-iter", type=int, default=None, help="Override upper-level ALNS iteration cap.")
    parser.add_argument("--output", type=str, default="", help="Optional CSV path to write per-run metrics.")
    args = parser.parse_args()

    rows = []
    for env_seed in args.seeds:
        for r in range(args.repeats):
            row = run_once(args.scale, env_seed, r, args.time_limit, args.max_iter)
            rows.append(row)
            print(
                f"[{row['scale']} seed={row['env_seed']} rep={row['repeat_idx']:02d} q={row['solver_seed']}] "
                f"SP-OBJ={row['sp_obj']:.2f} | OBJ={row['obj']:.2f} | "
                f"Compl={100.0 * row['completion_rate']:.1f}% | "
                f"Wait={row['total_wait_s']:.1f}s | Viol={row['energy_violations']} | "
                f"Wall={row['total_wall_s']:.2f}s"
            )

    if args.output and rows:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {len(rows)} run records to {out_path}")


if __name__ == "__main__":
    main()
