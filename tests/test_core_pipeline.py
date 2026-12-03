"""Core pipeline verification tests for JUTACS-ALNS and CTD-SIPP+."""
from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.scale_configs import get_scale_config, solver_seed_for
from env.jutacs_env import JUTACSEnv
from scripts.run_jutacs_alns import run_once


def test_scale_configs_match_paper_parameters():
    expected = {
        "small": (20, 3, 3, 5000.0, 60.0, 1500),
        "medium": (50, 5, 5, 8000.0, 120.0, 3000),
        "large": (100, 8, 8, 12000.0, 300.0, 5000),
        "xlarge": (200, 12, 10, 20000.0, 600.0, 8000),
    }
    for scale, (n_tasks, n_uavs, n_stations, horizon, t_cap, it_cap) in expected.items():
        env_cfg, alns_cfg = get_scale_config(scale)
        assert env_cfg["NUM_TASKS"] == n_tasks
        assert env_cfg["NUM_UAVS"] == n_uavs
        assert env_cfg["NUM_STATIONS"] == n_stations
        assert env_cfg["MAX_EPISODE_TIME"] == horizon
        assert env_cfg["SPAN_MEAN"] == 330.0
        assert env_cfg["SPAN_STD"] == 40.0
        assert env_cfg["SPAN_CLIP"] == (260, 420)
        assert env_cfg["POINT_TASK_RATIO"] == 0.2
        assert env_cfg["POINT_SERVICE_TIME"] == 30.0
        assert env_cfg["V_INSPECT_SPEED"] == 5.0
        assert env_cfg["V_TRANSIT_SPEED"] == 15.0
        assert env_cfg["MAX_BATTERY"] == 500.0
        assert env_cfg["P_FLY"] == 1.0
        assert env_cfg["P_HOV"] == 3.0
        assert env_cfg["CHARGE_RATE"] == 5.0
        assert env_cfg["CBS_HEADWAY"] == 2.0
        assert env_cfg["SIPP_MAX_WAIT"] == 60.0
        assert env_cfg["SIPP_MAX_EXPAND"] == 5000
        assert alns_cfg["TIME_LIMIT"] == t_cap
        assert alns_cfg["MAX_ITER"] == it_cap
        assert alns_cfg["SA_T0"] == 60.0
        assert alns_cfg["SA_ALPHA"] == 0.999
        assert alns_cfg["UPDATE_PERIOD"] == 20
        assert alns_cfg["W_TAIL_ALIGN"] == 0.05

    assert solver_seed_for(42, 0) == 42
    assert solver_seed_for(42, 1) == 420001
    assert solver_seed_for(46, 49) == 460049


def test_corridor_instance_generation():
    env_cfg, _ = get_scale_config("small")
    env = JUTACSEnv(env_cfg)
    env.reset(seed=42)
    assert env.N == 20
    assert env.K == 3
    assert env.M == 3
    assert env.planner.G.number_of_nodes() > 0
    assert env.planner.G.number_of_edges() > 0


def test_end_to_end_jutacs_alns_and_ctd_sipp_execution():
    row = run_once("small", env_seed=42, repeat_idx=0, time_limit=3.0, max_iter=80)
    assert row["tasks_done"] == 20
    assert row["n_missed"] == 0
    assert row["completion_rate"] == 1.0
    assert row["energy_violations"] == 0
    assert row["obj"] > 0.0
    assert row["sp_obj"] > 0.0


def test_bundled_results_align_with_paper():
    results_dir = ROOT / "results"
    expected_means = {
        "runs_small_20tasks_50repeats.csv": (250, 738.8, 2580.8),
        "runs_medium_50tasks_50repeats.csv": (250, 2607.1, 7589.4),
        "runs_large_100tasks_50repeats.csv": (250, 6244.3, 16327.8),
    }
    for fname, (exp_n, exp_sp, exp_obj) in expected_means.items():
        with (results_dir / fname).open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == exp_n
        assert all(int(r["n_missed"]) == 0 and int(r["energy_violations"]) == 0 for r in rows)
        assert round(statistics.mean(float(r["sp_obj"]) for r in rows), 1) == exp_sp
        assert round(statistics.mean(float(r["obj"]) for r in rows), 1) == exp_obj

    with (results_dir / "ctd_sipp_headway_h1_to_h4.csv").open(encoding="utf-8") as f:
        sipp_rows = list(csv.DictReader(f))
    assert len(sipp_rows) == 240
    h2 = [r for r in sipp_rows if float(r["headway_s"]) == 2.0]
    assert len(h2) == 60
    assert round(statistics.mean(float(r["obj"]) for r in h2), 1) == 21613.1
    assert round(statistics.mean(float(r["queue_wait_s"]) for r in h2), 1) == 92.0
    assert sum(int(r["energy_violations"]) for r in sipp_rows) == 0
