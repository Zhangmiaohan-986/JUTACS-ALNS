"""Energy-feasible lower-level CTD-SIPP+ route executor and charging scheduler.

Implements Algorithm 3 from the paper:
- Event-driven multi-UAV path planning over the continuous-time corridor graph.
- Explicit per-slot station release bookkeeping (F_{sm}) enforcing station capacity C_s.
- Pre-charging queue-hovering energy check (B^-_{kc} >= P^{hov} W_{kc}) and
  post-wait charging duration computation.
- Deterministic nearest-charging recourse with configurable hover-energy reserve
  to maintain energy feasibility during execution.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ENERGY_TOL = 1e-4


def _snapshot_env(env) -> Tuple[Any, Dict[str, np.ndarray], List[List[float]], List[int]]:
    lo = env.lower_solver
    lower = None
    if lo is not None:
        lower = (
            deepcopy(lo.rtable),
            dict(lo._uav_finish),
            (lo._n_calls, lo._n_fallback, lo._n_resolved_with_wait, lo._conflict_exposure_count),
        )
    arrays = {
        name: getattr(env, name).copy()
        for name in (
            "uav_pos",
            "uav_battery",
            "uav_free_time",
            "uav_eta",
            "uav_target_station",
            "uav_assigned_task",
            "task_assigned",
            "task_status",
            "task_done",
        )
    }
    return lower, arrays, [list(x) for x in env.station_release_times], [len(s) for s in env.uav_flight_segments]


def _restore_env(env, snapshot) -> None:
    lower, arrays, releases, seg_counts = snapshot
    lo = env.lower_solver
    if lo is not None and lower is not None:
        table, fin, counters = lower
        lo.rtable = table
        lo.sipp.rtable = table
        lo._uav_finish = fin
        lo._n_calls, lo._n_fallback, lo._n_resolved_with_wait, lo._conflict_exposure_count = counters
    for name, val in arrays.items():
        getattr(env, name)[...] = val
    env.station_release_times = releases
    for k, n in enumerate(seg_counts):
        del env.uav_flight_segments[k][n:]
    if hasattr(env, "last_execution_failure"):
        env.last_execution_failure = None


class CTDSIPPExecutor:
    """Transaction-safe wrapper around JUTACSEnv for energy-checked execution."""

    def __init__(self, env, mode: str = "recourse", reserve_hover_s: float = 30.0):
        if mode not in ("strict", "recourse"):
            raise ValueError(f"Unsupported execution mode: {mode}")
        self.env = env
        self.mode = mode
        self.margin_e = float(reserve_hover_s) * float(env.cfg["P_HOV"])
        self.fixed_env = hasattr(env, "_preview_station_slot")
        self._station_time_cache: Dict[Tuple[int, int], float] = {}
        from env.micro_planner import compute_charge_time

        self._compute_charge_time = compute_charge_time

    def _station_times(self, k: int) -> List[Tuple[float, int]]:
        env = self.env
        src = int(env._nearest_graph_node(env.uav_pos[k]))
        out: List[Tuple[float, int]] = []
        for s in range(env.M):
            key = (src, s)
            if key not in self._station_time_cache:
                dst = int(env.station_node_ids[s])
                if src == dst:
                    t = 0.0
                else:
                    try:
                        path, t, _ = env.planner.find_fastest_path(src, dst)
                        t = float(t) if path else float("inf")
                    except Exception:
                        t = float("inf")
                self._station_time_cache[key] = t
            out.append((self._station_time_cache[key], s))
        return sorted(out)

    def try_task(self, k: int, task_idx: int, check_reserve: bool) -> str:
        env = self.env
        snap = _snapshot_env(env)
        b0 = float(env.uav_battery[k])
        n0 = len(env.uav_flight_segments[k])
        if hasattr(env, "last_execution_failure"):
            env.last_execution_failure = None
        env._assign_task(k, task_idx)
        if getattr(env, "last_execution_failure", None):
            _restore_env(env, snap)
            return "energy"
        if not env.task_assigned[task_idx] or len(env.uav_flight_segments[k]) == n0:
            _restore_env(env, snap)
            return "fail"
        if float(env.uav_flight_segments[k][-1]["energy"]) > b0 + ENERGY_TOL:
            _restore_env(env, snap)
            return "energy"
        if check_reserve and not self._can_reach_station(k):
            _restore_env(env, snap)
            return "reserve"
        return "ok"

    def _can_reach_station(self, k: int, n_try: int = 3) -> bool:
        """Trial check (rolled back) verifying reachability to a charging station with reserve."""
        env = self.env
        tau0 = env.tau
        tried = 0
        for t, s in self._station_times(k):
            if not np.isfinite(t) or tried >= n_try:
                break
            tried += 1
            snap = _snapshot_env(env)
            env.tau = max(float(tau0), float(env.uav_free_time[k]))
            b_before = float(env.uav_battery[k])
            n0 = len(env.uav_flight_segments[k])
            try:
                res = self.try_station(k, s)
                need = float(env.uav_flight_segments[k][-1]["energy"]) if len(env.uav_flight_segments[k]) > n0 else 0.0
            finally:
                _restore_env(env, snap)
                env.tau = tau0
            if res == "ok" and need + self.margin_e <= b_before + 1e-9:
                return True
        return False

    def try_station(self, k: int, station_idx: int) -> str:
        env = self.env
        snap = _snapshot_env(env)
        b0 = float(env.uav_battery[k])
        n0 = len(env.uav_flight_segments[k])
        prev_free = float(env.uav_free_time[k])
        if hasattr(env, "last_execution_failure"):
            env.last_execution_failure = None
        env._fly_to_station(k, station_idx)
        if getattr(env, "last_execution_failure", None):
            _restore_env(env, snap)
            return "energy"
        if len(env.uav_flight_segments[k]) == n0:
            return "ok" if float(env.uav_free_time[k]) >= prev_free else "fail"
        seg = env.uav_flight_segments[k][-1]
        if float(seg["energy"]) > b0 + ENERGY_TOL:
            _restore_env(env, snap)
            return "energy"
        if not self.fixed_env and float(seg.get("queue_hover_energy", 0.0)) > 0:
            maxb, rate = float(env.cfg["MAX_BATTERY"]), float(env.cfg["CHARGE_RATE"])
            bat = b0 - float(seg["energy"])
            ct = float(self._compute_charge_time(bat, maxb, rate))
            old_fin = float(seg["charge_finish_time"])
            fin = float(seg["charge_start_time"]) + ct
            rel = env.station_release_times[station_idx]
            for i in range(len(rel) - 1, -1, -1):
                if abs(float(rel[i]) - old_fin) < 1e-9:
                    rel[i] = fin
                    break
            seg.update(
                charge_duration=ct,
                charge_finish_time=fin,
                finish_time=fin,
                battery_before_charge=bat,
                charge_energy_added=maxb - bat,
            )
            env.uav_free_time[k] = fin
            env.uav_eta[k] = fin
        return "ok"

    def charge_nearest(self, k: int, exclude: Optional[int] = None) -> Optional[int]:
        for t, s in self._station_times(k):
            if s == exclude or not np.isfinite(t):
                continue
            if self.try_station(k, s) == "ok":
                return s
        return None


def execute_routes(
    env,
    routes: List[List[int]],
    seed: int,
    mode: str = "recourse",
    planning_priority: str = "default",
    priority_seed: int = 31001,
    service_scale: float = 1.0,
    reserve_hover_s: float = 30.0,
) -> Dict[str, Any]:
    """Execute a multi-UAV route plan using CTD-SIPP+ and return execution diagnostics."""
    from core.static_evaluator import _advance_route_executor_clock

    env.reset(seed=seed)
    if service_scale != 1.0:
        env.tasks_info[:, 6] = env.tasks_info[:, 6] * float(service_scale)
    runner = CTDSIPPExecutor(env, mode=mode, reserve_hover_s=reserve_hover_s)
    K, N = env.K, env.N
    rank = np.empty(K, dtype=int)
    rank[np.random.default_rng(priority_seed).permutation(K)] = np.arange(K)
    nxt = [0] * K
    maxb = float(env.cfg["MAX_BATTERY"])
    just_charged = [float(env.uav_battery[k]) >= maxb - 1e-6 for k in range(K)]
    stranded = set()
    stats = dict(
        forced_insertions=0,
        redirects=0,
        skipped_energy=0,
        skipped_duplicate=0,
        stranded_uavs=0,
        rejections=0,
    )
    status, invalid, stopped = "ok", "", False
    max_dispatch = max(sum(len(r) for r in routes) * 3 + 4 * K + 16, 32)
    dispatches = 0

    while dispatches < max_dispatch:
        if bool(env.task_assigned.all()):
            env._finish_pending_assigned_tasks()
            env.done = True
            break
        active = [k for k in range(K) if nxt[k] < len(routes[k]) and k not in stranded]
        if not active:
            status = "routes_exhausted"
            stopped = not bool(env.task_assigned.all())
            break
        ready = [k for k in active if env.uav_free_time[k] <= env.tau + 1e-6]
        if not ready:
            fut = [float(env.uav_free_time[k]) for k in range(K) if env.uav_free_time[k] > env.tau + 1e-6]
            if not fut:
                status, invalid, stopped = "scheduler_error", "no_future_event", True
                break
            _advance_route_executor_clock(env, min(fut))
            if env.tau >= float(env.cfg["MAX_EPISODE_TIME"]):
                status, stopped = "timeout", True
                break
            continue

        if planning_priority == "default":
            cur = min(ready, key=lambda q: (float(env.uav_free_time[q]), q))
        elif planning_priority == "reverse_tie":
            cur = min(ready, key=lambda q: (float(env.uav_free_time[q]), -q))
        elif planning_priority == "deadline":
            def _deadline_key(q: int):
                t = next((int(a) for a in routes[q][nxt[q]:] if 0 <= int(a) < N), None)
                return (float(env.tasks_info[t, 8]) if t is not None else float("inf"), float(env.uav_free_time[q]), q)

            cur = min(ready, key=_deadline_key)
        elif planning_priority == "random":
            cur = min(ready, key=lambda q: (int(rank[q]), float(env.uav_free_time[q]), q))
        else:
            raise ValueError(f"Unknown planning_priority: {planning_priority}")

        env.current_uav = int(cur)
        action = int(routes[cur][nxt[cur]])
        dispatches += 1

        if 0 <= action < N:
            if env.task_assigned[action] or env.task_done[action]:
                if mode == "recourse":
                    stats["skipped_duplicate"] += 1
                    nxt[cur] += 1
                    continue
                status, invalid, stopped = "invalid_route", "task_already_assigned", True
                break
            res = runner.try_task(cur, action, check_reserve=(mode == "recourse"))
            if res == "ok":
                nxt[cur] += 1
                just_charged[cur] = False
                continue
            stats["rejections"] += 1
            if mode != "recourse":
                reason = "execution_energy_infeasible" if res == "energy" else "task_assignment_failed"
                status, invalid, stopped = "invalid_route", reason, True
                break
            if res == "fail" or just_charged[cur]:
                stats["skipped_energy" if res != "fail" else "skipped_duplicate"] += 1
                nxt[cur] += 1
                continue
            station = runner.charge_nearest(cur)
            if station is None:
                stranded.add(cur)
                stats["stranded_uavs"] += 1
                continue
            stats["forced_insertions"] += 1
            just_charged[cur] = True
        elif N <= action < N + env.M:
            res = runner.try_station(cur, action - N)
            if res == "ok":
                nxt[cur] += 1
                just_charged[cur] = True
                continue
            stats["rejections"] += 1
            if mode != "recourse":
                reason = "execution_energy_infeasible" if res == "energy" else "station_dispatch_failed"
                status, invalid, stopped = "invalid_route", reason, True
                break
            station = runner.charge_nearest(cur, exclude=action - N)
            nxt[cur] += 1
            if station is None:
                stranded.add(cur)
                stats["stranded_uavs"] += 1
                continue
            stats["redirects"] += 1
            just_charged[cur] = True
        else:
            status, invalid, stopped = "invalid_route", "action_out_of_range", True
            break

        if bool(env.task_assigned.all()):
            env._finish_pending_assigned_tasks()
            env.done = True
            break

    if dispatches >= max_dispatch and status == "ok":
        status, invalid, stopped = "dispatch_limit", "max_dispatch_reached", True
    if not env.done:
        env._finish_pending_assigned_tasks()
        env.done = True

    wait_total = 0.0
    n_fallback = 0
    conflict_exposure = 0
    queue_wait = 0.0
    station_visits = 0
    for segs in env.uav_flight_segments:
        for seg in segs:
            wait_total += float(seg.get("wait_time", 0.0))
            n_fallback += int(not seg.get("conflict_resolved", True))
            conflict_exposure += int(seg.get("conflict_exposure_count", 0))
            if int(seg.get("task_idx", 0)) == -1:
                station_visits += 1
                queue_wait += float(seg.get("queue_wait", 0.0))

    done = int(env.task_done.sum())
    return dict(
        makespan=float(env.tau),
        tasks_done=done,
        tasks_total=int(N),
        completion_rate=done / max(N, 1),
        wait_time_sum=wait_total,
        queue_wait_sum=queue_wait,
        station_visits=station_visits,
        n_fallback=int(n_fallback),
        conflict_exposure_count=int(conflict_exposure),
        executor_status=status,
        invalid_reason=invalid,
        stopped_early=bool(stopped),
        lower_solver_stats=env.lower_solver.stats() if env.lower_solver else None,
        **stats,
    )


def check_energy_violations(env, initial_battery: np.ndarray) -> Tuple[int, float]:
    """Verify segment-by-segment battery feasibility over executed UAV segments."""
    maxb = float(env.cfg["MAX_BATTERY"])
    n_violations = 0
    total_deficit = 0.0
    for k, segs in enumerate(env.uav_flight_segments):
        b = float(initial_battery[k])
        for seg in segs:
            e = float(seg.get("energy", 0.0))
            if e > b + ENERGY_TOL:
                n_violations += 1
                total_deficit += e - b
            b = maxb if int(seg.get("task_idx", 0)) == -1 else max(0.0, b - e)
    return n_violations, total_deficit
