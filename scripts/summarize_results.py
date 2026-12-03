#!/usr/bin/env python3
"""Verify and summarize the bundled JUTACS-ALNS (50-repeat) and CTD-SIPP+ results."""
from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def summarize_jutacs_50_runs() -> None:
    print("=" * 88)
    print("JUTACS-ALNS 50-Repeat Multi-Scale Summary (20 / 50 / 100 Tasks; 250 runs/scale)")
    print("=" * 88)
    header = f"{'Scale':<8s} {'Runs':>5s} {'Full%':>6s} {'SP-OBJ':>9s} {'Mean OBJ':>10s} {'Run SD':>8s} {'W-SD':>8s} {'Path':>9s} {'Wait(s)':>8s} {'Time(s)':>8s}"
    print(header)
    print("-" * 88)

    files = [
        ("small", RESULTS_DIR / "runs_small_20tasks_50repeats.csv"),
        ("medium", RESULTS_DIR / "runs_medium_50tasks_50repeats.csv"),
        ("large", RESULTS_DIR / "runs_large_100tasks_50repeats.csv"),
    ]
    for scale, path in files:
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        n = len(rows)
        full_pct = 100.0 * sum(
            1 for r in rows if int(r["n_missed"]) == 0 and int(r["energy_violations"]) == 0
        ) / n
        objs = [float(r["obj"]) for r in rows]
        sps = [float(r["sp_obj"]) for r in rows]
        paths = [float(r["path_cost"]) for r in rows]
        waits = [float(r["total_wait_s"]) for r in rows]
        times = [float(r["runtime_s"]) for r in rows]

        by_seed = defaultdict(list)
        for r in rows:
            by_seed[int(r["env_seed"])].append(float(r["obj"]))
        within_sds = [statistics.stdev(vals) for vals in by_seed.values()]
        w_sd = statistics.mean(within_sds)

        print(
            f"{scale:<8s} {n:>5d} {full_pct:>6.1f} {statistics.mean(sps):>9.1f} "
            f"{statistics.mean(objs):>10.1f} {statistics.stdev(objs):>8.1f} {w_sd:>8.1f} "
            f"{statistics.mean(paths):>9.1f} {statistics.mean(waits):>8.1f} {statistics.mean(times):>8.1f}"
        )


def summarize_ctd_sipp() -> None:
    path = RESULTS_DIR / "ctd_sipp_headway_h1_to_h4.csv"
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_h = defaultdict(list)
    for r in rows:
        by_h[float(r["headway_s"])].append(r)

    print("\n" + "=" * 88)
    print("CTD-SIPP+ Lower-Level Coordination Summary (60 Fixed Plans across h = 1..4 s)")
    print("=" * 88)
    print(f"{'h (s)':>6s} {'Plans':>6s} {'Mean OBJ':>10s} {'Confl/run':>10s} {'Runs w/Confl':>13s} {'Queue(s)':>9s} {'PathWait(s)':>12s} {'Compl(%)':>9s} {'EngViol':>8s}")
    print("-" * 88)
    for h in sorted(by_h):
        grp = by_h[h]
        n = len(grp)
        mean_obj = statistics.mean(float(r["obj"]) for r in grp)
        mean_confl = statistics.mean(int(r["confirmed_conflicts"]) for r in grp)
        runs_confl = sum(1 for r in grp if int(r["confirmed_conflicts"]) > 0)
        mean_q = statistics.mean(float(r["queue_wait_s"]) for r in grp)
        mean_pw = statistics.mean(float(r["path_wait_s"]) for r in grp)
        mean_compl = 100.0 * statistics.mean(float(r["completion_rate"]) for r in grp)
        ev = sum(int(r["energy_violations"]) for r in grp)
        print(
            f"{h:>6.1f} {n:>6d} {mean_obj:>10.1f} {mean_confl:>10.3f} "
            f"{f'{runs_confl}/{n}':>13s} {mean_q:>9.1f} {mean_pw:>12.2f} {mean_compl:>9.2f} {ev:>8d}"
        )


if __name__ == "__main__":
    summarize_jutacs_50_runs()
    summarize_ctd_sipp()
