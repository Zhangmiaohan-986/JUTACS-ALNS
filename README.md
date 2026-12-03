# JUTACS-ALNS: Joint Task Allocation and Coordinated Scheduling for Multi-UAV Power-Line Inspection

Core algorithm implementation, 220-kV hierarchical corridor instance generator, and repeated experimental results for the paper:

> **Joint Task Allocation and Coordinated Scheduling for Multi-UAV Power-Line Inspection in Low-Altitude Corridor Networks**

## Overview

This repository releases the core components of the proposed two-layer **JUTACS-ALNS + CTD-SIPP+** framework:

1. **220-kV Hierarchical Corridor & Instance Generator (`configs/`, `env/`):** Constructs the three-dimensional corridor-portal-station graph $G(\eta)$ integrating an auxiliary station-access layer ($L_0$), dual-side inspection lanes ($I$) with cross-links, a high-speed transit layer ($L_1$), fixed interlayer portals, charging-access terminals, and heterogeneous `LINE`/`POINT` inspection tasks.
2. **Upper-Level JUTACS-ALNS Solver (`core/jutacs_alns.py`, `core/micro_milp_highs.py`):** Searches task assignments, visit orders, and candidate charging visits under the static planning objective (`SP-OBJ`) using problem-specific destroy/repair operators (line-temporal Shaw, time-window bottleneck, charging-detour saving, tail-aware balancing, large-pulse removal, regret-$k$, load-balanced, station-aware greedy, corridor-block, and open-source HiGHS Micro-MILP fragment reconstruction).
3. **Lower-Level CTD-SIPP+ Coordinator & Energy-Feasible Executor (`env/reservation_table.py`, `env/sipp_planner.py`, `env/lower_solver.py`, `core/ctd_sipp_executor.py`):** Schedules continuous-time paths and finite-capacity parallel charging slots ($F_{sm}$) enforcing same-direction entry headway ($h$), opposite-direction mutual exclusion, critical-node reservations, and pre-charging queue-hovering energy checks to evaluate realized execution cost (`OBJ`).
4. **Bundled Experimental Data (`results/`):**
   - **JUTACS-ALNS 50-repeat datasets** across the 20-, 50-, and 100-task scales (5 instances $\times$ 50 matched searches = 250 runs per scale; 750 runs total), plus scale- and instance-level summaries.
   - **CTD-SIPP+ lower-level coordination datasets** on 60 fixed route plans across $h \in \{1, 2, 3, 4\}\,\mathrm{s}$ (240 evaluations total).

## Repository Structure

```text
JUTACS-ALNS/
├── LICENSE
├── README.md
├── requirements.txt
├── configs/
│   └── scale_configs.py          # Scale & algorithm parameters aligned with Table S1
├── env/
│   ├── scenario.py               # 220-kV corridor graph and task generator
│   ├── scenario_env.py           # Structured scenario wrapper
│   ├── micro_planner.py          # Corridor graph utilities and shortest-path helpers
│   ├── reservation_table.py      # Continuous-time edge headway, exclusion, and node reservations
│   ├── sipp_planner.py           # Safe Interval Path Planning over corridor edges
│   ├── lower_solver.py           # CTD-SIPP+ segment planner with bounded fallback
│   ├── metrics_collector.py      # Execution metric aggregation
│   └── jutacs_env.py             # Corridor scheduling environment
├── core/
│   ├── objective_terms.py        # Static and execution cost term definitions
│   ├── static_evaluator.py       # Static SP-OBJ and execution metric evaluation
│   ├── ctd_sipp_executor.py      # Algorithm 3 per-slot charging and energy-feasible executor
│   ├── jutacs_alns.py            # JUTACS-ALNS operators and adaptive search loop
│   └── micro_milp_highs.py       # Open-source SciPy/HiGHS Micro-MILP fragment repair (R5)
├── scripts/
│   ├── generate_instances.py     # Generate 220-kV instances and inspect topology metadata
│   ├── run_jutacs_alns.py        # Run JUTACS-ALNS + CTD-SIPP+ (single or 50-repeat protocol)
│   └── summarize_results.py      # Recompute summary statistics from bundled CSV records
├── results/
│   ├── runs_small_20tasks_50repeats.csv
│   ├── runs_medium_50tasks_50repeats.csv
│   ├── runs_large_100tasks_50repeats.csv
│   ├── summary_by_scale.csv
│   ├── summary_by_instance.csv
│   ├── ctd_sipp_headway_h1_to_h4.csv
│   └── ctd_sipp_summary_by_headway.csv
└── tests/
    └── test_core_pipeline.py     # Parameter-alignment, pipeline, and result verification tests
```

## Key Parameters (Aligned with Manuscript Section V-A & Table S1)

| Parameter | Value | Description |
|---|---|---|
| Tower span distribution | $\mathcal{N}(330, 40^2)\,\mathrm{m}$ clipped to $[260, 420]\,\mathrm{m}$ | 220-kV corridor span scale |
| Layer heights | $L_0 \approx 25\,\mathrm{m}$, $I \approx +15\,\mathrm{m}$ above $z^{\rm gw}$, $L_1 \approx 100\,\mathrm{m}$ AGL | Auxiliary, inspection, transit layers |
| Task composition | 80% `LINE` / 20% `POINT` (30 s hover service) | Heterogeneous inspection workload |
| Speeds ($v^I / v^T$) | 5 / 15 m/s | Inspection / transit flight speeds |
| Energy & charging | $B^{\max}=500$, $P^{\mathrm{fly}}=1$, $P^{\mathrm{hov}}=3$, $\gamma=5$ | Model energy units & rates |
| Corridor safety & limits | $h=2\,\mathrm{s}$, $W^{\max}=60\,\mathrm{s}$, $E^{\max}=5{,}000$ | Same-direction headway & CTD-SIPP+ limits |
| ALNS defaults | $T_0=60$, $\alpha=0.999$, $T_u=20$, removal $[0.12, 0.34]$, $w^C=0.05$ | Domain profile (small–large) |
| Search caps (20 / 50 / 100 / 200) | 60 s / 1,500; 120 s / 3,000; 300 s / 5,000; 600 s / 8,000 iter | Time or iteration cap |
| Search seed rule | $q(s, 0) = s$, $q(s, r) = 10{,}000\,s + r$ ($r = 1,\dots,49$) | Common stochastic search seeds |

## Quick Start

### 1. Environment Setup

Python 3.9–3.11 is recommended. No commercial solver license is required (the Micro-MILP fragment operator uses open-source HiGHS via `scipy.optimize.milp`).

```bash
pip install -r requirements.txt
```

### 2. Generate and Inspect 220-kV Corridor Instances

```bash
python scripts/generate_instances.py --scales small medium large --seeds 42 43 44 45 46
```

### 3. Run JUTACS-ALNS + CTD-SIPP+

Run a quick single-seed demonstration (5 s budget):

```bash
python scripts/run_jutacs_alns.py --scale small --seeds 42 --repeats 1 --time-limit 5
```

Run the full 50-repeat protocol on the small scale (seeds 42–46 $\times$ 50 repeats):

```bash
python scripts/run_jutacs_alns.py --scale small --seeds 42 43 44 45 46 --repeats 50 --output outputs/small_50.csv
```

### 4. Verify Bundled Experimental Results & Run Tests

```bash
python scripts/summarize_results.py
pytest -q
```

## Bundled Result Summary

Running `python scripts/summarize_results.py` directly reproduces the JUTACS-ALNS metrics reported in Tables II and VI (250 runs per scale, zero energy violations, 100.0% full task completion):

| Scale | Runs | Full (%) | Mean SP-OBJ | Mean OBJ | Run SD | Within-Instance SD | Path Cost | Mean Wait (s) | Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small (20 tasks, 3 UAVs) | 250 | 100.0 | 738.8 | 2,580.8 | 127.2 | 62.1 | 713.4 | 32.7 | 51.3 |
| Medium (50 tasks, 5 UAVs) | 250 | 100.0 | 2,607.1 | 7,589.4 | 254.0 | 217.4 | 2,559.2 | 121.2 | 123.6 |
| Large (100 tasks, 8 UAVs) | 250 | 100.0 | 6,244.3 | 16,327.8 | 646.2 | 349.6 | 6,117.8 | 325.5 | 311.9 |

Bundled CTD-SIPP+ lower-level coordination results on 60 fixed route plans across $h \in \{1, 2, 3, 4\}\,\mathrm{s}$ (Section V-G & Fig. 13, zero energy violations):

| Headway $h$ (s) | Plans | Mean OBJ | Mean Confirmed Conflicts | Runs with Conflicts | Mean Queue Wait (s) | Mean Path Wait (s) | Mean Completion (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 60 | 21,635.0 | 0.033 | 2/60 | 92.9 | 3.70 | 99.65 |
| 2.0 | 60 | 21,613.1 | 0.050 | 3/60 | 92.0 | 7.15 | 99.55 |
| 3.0 | 60 | 21,624.6 | 0.050 | 3/60 | 90.6 | 10.30 | 99.55 |
| 4.0 | 60 | 21,659.8 | 0.083 | 5/60 | 93.4 | 13.61 | 99.65 |

## License & Contact

This repository is released under a **Non-Commercial Academic Research License** (see [LICENSE](LICENSE)).

- **Academic & Scientific Research Only:** Free for academic research, teaching, and reproducibility verification.
- **No Commercial Use:** Commercial use, redistribution, or deployment in commercial products or services is strictly prohibited without prior written authorization.
- **Collaboration & Discussion:** Researchers interested in discussing low-altitude corridor scheduling, multi-UAV inspection, or research collaboration are warmly welcome to reach out via email: **957280927@qq.com**.

---

**开源与合作声明（中文）：** 本仓库代码与数据仅限**学术研究与科研教学**用途，**禁止任何形式的商业使用**。欢迎各位学者、同学围绕低空走廊多无人机巡检调度开展学术交流与合作，如有合作意向或问题讨论，请联系邮箱：**957280927@qq.com**。
