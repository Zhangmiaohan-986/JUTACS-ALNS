"""Scale-specific environment and JUTACS-ALNS configurations.

All physical, operational, and algorithmic parameters match the revised paper
(Sections III, IV, and V-A; Supplementary Table S1).
"""
from __future__ import annotations

from typing import Any, Dict, Tuple


# Shared corridor and lower-level coordination settings used in all evaluations.
ENV_COMMON_OVERRIDES: Dict[str, Any] = {
    "CORRIDOR_SIDE_MODE": "dual",
    "CROSS_LINK_MODE": "periodic",
    "CROSS_LINK_EVERY_N_SPANS": 2,
    "STATION_LAYOUT": "portal_anchored",
    "STATION_CAPACITY": 1,
    "CONFLICT_RESOLUTION_MODE": "ctd_sipp",
    "CBS_HEADWAY": 2.0,
    "SIPP_MAX_WAIT": 60.0,
    "SIPP_MAX_EXPAND": 5000,
    "FORCE_COMPLETE": True,
    "W_TAIL_ALIGN": 0.05,
}

# Default JUTACS-ALNS parameters for small, medium, and large instances.
ALNS_DEFAULT_CONFIG: Dict[str, Any] = {
    "OPERATOR_PROFILE": "domain",
    "OBJECTIVE_MODE": "aligned_tail",
    "MICRO_MILP_BACKEND": "highs_fast",
    "SA_T0": 60.0,
    "SA_ALPHA": 0.9990,
    "DESTROY_MIN": 0.12,
    "DESTROY_MAX": 0.34,
    "UPDATE_PERIOD": 20,
    "SEARCH_TAIL_BOOST": 4.0,
    "RELINK_INTERVAL": 25,
    "RESTART_STAGNATION": 75,
    "LOCAL_SEARCH_PASSES": 3,
    "FULL_LS_INTERVAL": 30,
    "LIGHT_LS_TRIALS": 120,
    "FORCE_COMPLETE": True,
    "W_TAIL_ALIGN": 0.05,
}

# Extra-large fast profile for 200-task instances.
ALNS_XLARGE_FAST_OVERRIDES: Dict[str, Any] = {
    "OPERATOR_PROFILE": "xlarge_hybrid",
    "DESTROY_PROFILE": "xlarge_hybrid",
    "REPAIR_PROFILE": "xlarge_hybrid",
    "SEARCH_TAIL_BOOST": 1.0,
    "DESTROY_MIN": 0.03,
    "DESTROY_MAX": 0.10,
    "LOCAL_SEARCH_PASSES": 1,
    "LIGHT_LOCAL_SEARCH_PASSES": 1,
    "LIGHT_LS_TRIALS": 20,
    "ENABLE_REPAIR_FALLBACK": False,
    "XLARGE_INSERT_GAP_CAND": 6,
    "XLARGE_RANDOM_INSERT_GAP_CAND": 8,
    "XLARGE_SEED_INSERT_GAP_CAND": 24,
    "XLARGE_SEED_ROUTE_GAP_CAND": 12,
    "XLARGE_MAX_SEQS_PER_GAP": 5,
    "XLARGE_DESTROY_Q_MAX": 12,
    "XLARGE_REGRET_SCAN_CAP": 6,
    "XLARGE_ITERATION_SLACK_SEC": 8.0,
    "XLARGE_REPAIR_EXACT_EVAL": False,
    "XLARGE_REPAIR_EXACT_TOP_K": 6,
    "ALLOW_FULL_LOCAL_SEARCH": False,
    "ENABLE_FINAL_POLISH": False,
}

# Search time and iteration caps per scale (whichever occurs first).
SCALE_BUDGETS: Dict[str, Dict[str, Any]] = {
    "small": {"TIME_LIMIT": 60.0, "MAX_ITER": 1500},
    "medium": {"TIME_LIMIT": 120.0, "MAX_ITER": 3000},
    "large": {"TIME_LIMIT": 300.0, "MAX_ITER": 5000},
    "xlarge": {"TIME_LIMIT": 600.0, "MAX_ITER": 8000},
}

# Default hover-energy reserve (seconds) and priority tie-breaking seed.
DEFAULT_RESERVE_HOVER_S: float = 30.0
DEFAULT_PRIORITY_SEED: int = 31001
DEFAULT_INSTANCE_SEEDS = (42, 43, 44, 45, 46)


def solver_seed_for(env_seed: int, repeat_idx: int) -> int:
    """Deterministic search seed rule: q(s, 0) = s; q(s, r) = 10000*s + r."""
    return int(env_seed) if int(repeat_idx) == 0 else int(env_seed) * 10000 + int(repeat_idx)


def get_scale_config(scale: str = "small") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (env_cfg, alns_cfg) for the requested problem scale.

    Parameters
    ----------
    scale : {'small', 'medium', 'large', 'xlarge'}
        small  : 20 tasks,  3 UAVs,  3 charging stations
        medium : 50 tasks,  5 UAVs,  5 charging stations
        large  : 100 tasks, 8 UAVs,  8 charging stations
        xlarge : 200 tasks, 12 UAVs, 10 charging stations
    """
    base_env: Dict[str, Any] = {
        "MAP_SIZE": (1000.0, 1000.0, 200.0),
        "NUM_POWER_LINES": 4,
        "TOWERS_PER_LINE": 8,
        "SPAN_MEAN": 330.0,
        "SPAN_STD": 40.0,
        "SPAN_CLIP": (260, 420),
        "POINT_TASK_RATIO": 0.2,
        "TASK_BALANCE_MODE": "uniform",
        "TASK_PRIORITY_DIST": None,
        "V_INSPECT_SPEED": 5.0,
        "V_TRANSIT_SPEED": 15.0,
        "UAV_SPEED": 15.0,
        "POINT_SERVICE_TIME": 30.0,
        "MAX_FLIGHT_TIME": 2400.0,
        "MAX_EPISODE_TIME": 5000.0,
        "TASK_SERVICE_TIME_RANGE": (10, 60),
        "TASK_TIME_WINDOW_RANGE": (0, 2400),
        "MAX_BATTERY": 500.0,
        "LOW_BATTERY_TH": 50.0,
        "P_FLY": 1.0,
        "P_HOV": 3.0,
        "CHARGE_RATE": 5.0,
        "TASK_REWARD_BASE": 10.0,
        "TASK_PENALTY_LATE": -5.0,
        "TASK_PENALTY_MISS": -20.0,
        "QUEUE_PENALTY_COEF": 1.0,
        "CORRIDOR_TRANSIT_GRID_X": 4,
        "CORRIDOR_TRANSIT_GRID_Y": 4,
        "CORRIDOR_Z_LOWER_GRID": 25.0,
        "CORRIDOR_Z_TRANSIT_L1": 100.0,
        "CORRIDOR_Z_TRANSIT_L2": 130.0,
        "CORRIDOR_Z_INSPECT_ABOVE": 15.0,
        "CORRIDOR_SIDE_OFFSET": 12.0,
        "CORRIDOR_RAMP_PROB": 0.7,
        "CORRIDOR_AVOID_PROB": 0.5,
        "CORRIDOR_Z_AVOID_STEP": 20.0,
        "SEED": 42,
        "USE_CLOSED_LOOP": False,
        "USE_ACTION_FEAT": True,
        "TASK_PATH_COST_COEF": 0.02,
        "STATION_PATH_COST_COEF": 0.02,
        "ENERGY_COST_COEF": 0.0,
        "WAIT_PENALTY_COEF": 0.05,
        "CONFLICT_FALLBACK_PENALTY": -2.0,
        "MAX_LATE_RATIO": 5.0,
        "FORCE_COMPLETE": True,
        "MISS_PENALTY_FOJ": 10000.0,
        "INFEAS_PENALTY_FOJ": 1e7,
        "ENERGY_VIOLATION_COEF": 1e4,
        "HORIZON_VIOLATION_COEF": 1e4,
        "STRICT_STATIC_FEASIBILITY": False,
        "W_EARLY_RATIO": 0.3,
        "MAX_EARLY_RATIO": 2.0,
    }

    if scale == "small":
        env_override = {
            "NUM_TASKS": 20,
            "NUM_UAVS": 3,
            "NUM_STATIONS": 3,
            "MAX_EPISODE_TIME": 5000.0,
            "USE_CLOSED_LOOP": False,
            "TASK_REWARD_BASE": 0.0,
            "TASK_PATH_COST_COEF": 1.0,
            "STATION_PATH_COST_COEF": 1.0,
            "WAIT_PENALTY_COEF": 0.02,
            "QUEUE_PENALTY_COEF": 0.25,
        }
    elif scale == "medium":
        env_override = {
            "NUM_TASKS": 50,
            "NUM_UAVS": 5,
            "NUM_STATIONS": 5,
            "NUM_POWER_LINES": 6,
            "TOWERS_PER_LINE": 10,
            "MAX_EPISODE_TIME": 8000.0,
            "MAP_SIZE": (1500.0, 1500.0, 200.0),
            "USE_CLOSED_LOOP": True,
        }
    elif scale == "large":
        env_override = {
            "NUM_TASKS": 100,
            "NUM_UAVS": 8,
            "NUM_STATIONS": 8,
            "NUM_POWER_LINES": 8,
            "TOWERS_PER_LINE": 12,
            "MAX_EPISODE_TIME": 12000.0,
            "MAP_SIZE": (2000.0, 2000.0, 200.0),
            "USE_CLOSED_LOOP": True,
        }
    elif scale == "xlarge":
        env_override = {
            "NUM_TASKS": 200,
            "NUM_UAVS": 12,
            "NUM_STATIONS": 10,
            "NUM_POWER_LINES": 10,
            "TOWERS_PER_LINE": 15,
            "MAX_EPISODE_TIME": 20000.0,
            "MAP_SIZE": (3000.0, 3000.0, 200.0),
            "USE_CLOSED_LOOP": True,
        }
    else:
        raise ValueError(f"Unknown scale '{scale}'. Choose from small/medium/large/xlarge.")

    env_cfg = {**base_env, **env_override, **ENV_COMMON_OVERRIDES}
    alns_cfg = {**ALNS_DEFAULT_CONFIG, **SCALE_BUDGETS[scale]}
    if scale == "xlarge":
        alns_cfg.update(ALNS_XLARGE_FAST_OVERRIDES)
    return env_cfg, alns_cfg
