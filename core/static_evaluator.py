"""Static planning evaluator (SP-OBJ) and execution metric helpers for JUTACS."""

import numpy as np
from typing import Dict, List, Tuple, Optional

from core.objective_terms import compute_tw_penalty


# =============================================================================
# 1. 预计算成本矩阵 (未变)
# =============================================================================

def precompute_cost_matrix(env) -> Dict[tuple, Tuple[float, float]]:
    """
    一次性预计算所有 (源节点, 目标节点) 间的 A* 飞行时间和能耗。

    返回
    ----
    T : Dict[(src_type, src_idx, dst_type, dst_idx), (flight_time, energy)]
        type ∈ {'uav', 'task_entry', 'task_exit', 'station'}
    """
    planner = env.planner
    cfg = env.cfg
    p_fly = cfg['P_FLY']
    K, N, M = env.K, env.N, env.M

    task_entry_nodes = [int(env.task_graph_nodes[i, 0]) for i in range(N)]
    task_exit_nodes  = [int(env.task_graph_nodes[i, 1]) for i in range(N)]
    station_nodes    = [int(env.station_node_ids[m]) for m in range(M)]
    uav_nearest      = [env._nearest_graph_node(env.uav_pos[k]) for k in range(K)]

    component_id = None
    try:
        import networkx as nx  # type: ignore

        component_id = {}
        for cid, comp in enumerate(nx.connected_components(planner.G)):
            for node in comp:
                component_id[int(node)] = int(cid)
    except Exception:
        component_id = None

    def _cost(src_node: int, dst_node: int) -> Tuple[float, float]:
        if src_node == dst_node:
            return 0.0, 0.0
        if component_id is not None and component_id.get(src_node) != component_id.get(dst_node):
            return float('inf'), float('inf')
        path, ft, dist = planner.find_fastest_path(src_node, dst_node)
        if not path or ft == float('inf'):
            return float('inf'), float('inf')
        return float(ft), float(ft * p_fly)

    T: Dict[tuple, Tuple[float, float]] = {}

    for k in range(K):
        for i in range(N):
            T[('uav', k, 'task_entry', i)] = _cost(uav_nearest[k], task_entry_nodes[i])
    for k in range(K):
        for m in range(M):
            T[('uav', k, 'station', m)] = _cost(uav_nearest[k], station_nodes[m])
    for i in range(N):
        for j in range(N):
            if i != j:
                T[('task_exit', i, 'task_entry', j)] = _cost(
                    task_exit_nodes[i], task_entry_nodes[j])
    for i in range(N):
        T[('task_entry', i, 'task_exit', i)] = _cost(
            task_entry_nodes[i], task_exit_nodes[i])
    for i in range(N):
        for m in range(M):
            T[('task_exit', i, 'station', m)] = _cost(
                task_exit_nodes[i], station_nodes[m])
    for m in range(M):
        for i in range(N):
            T[('station', m, 'task_entry', i)] = _cost(
                station_nodes[m], task_entry_nodes[i])
    for m1 in range(M):
        for m2 in range(M):
            if m1 != m2:
                T[('station', m1, 'station', m2)] = _cost(
                    station_nodes[m1], station_nodes[m2])

    return T


# =============================================================================
# 2. 快速解评估 (未变)
# =============================================================================

def _count_planned_tasks(routes: List[List[int]], n_tasks: int) -> int:
    planned = set()
    for route in routes:
        for action in route:
            action = int(action)
            if 0 <= action < n_tasks:
                planned.add(action)
    return len(planned)


def evaluate_routes_static(
    env,
    routes: List[List[int]],
    T: Optional[Dict[tuple, Tuple[float, float]]] = None,
    strict: bool = False,
    return_breakdown: bool = False,
):
    """统一静态评价内核。

    Parameters
    ----------
    strict:
        False → 软 FOJ（path + tw + miss）
        True  → 严格可行 FOJ（额外加入电量/重复/不可达/horizon 惩罚）
    """
    if T is None:
        T = precompute_cost_matrix(env)

    cfg = env.cfg
    K, N, M = env.K, env.N, env.M

    p_fly = float(cfg['P_FLY'])
    p_hov = float(cfg.get('P_HOV', 0.0))
    max_episode_time = float(cfg.get('MAX_EPISODE_TIME', 3600.0))
    max_battery = float(cfg['MAX_BATTERY'])
    charge_rate = float(cfg.get('CHARGE_RATE', 1.0))
    miss_pen_soft = float(cfg.get('MISS_PENALTY_FOJ', 10000.0))
    infeas_penalty = float(cfg.get('INFEAS_PENALTY_FOJ', 1e7))
    energy_violation_coef = float(cfg.get('ENERGY_VIOLATION_COEF', 1e4))
    horizon_violation_coef = float(cfg.get('HORIZON_VIOLATION_COEF', 1e4))
    force_complete = bool(cfg.get('FORCE_COMPLETE', True))

    visited_count = np.zeros(N, dtype=np.int32)
    completion_times = np.zeros(K, dtype=np.float64)
    battery = np.array([float(env.uav_battery[k]) for k in range(K)], dtype=np.float64)

    path_cost_total = 0.0
    tw_penalty_total = 0.0
    energy_deficit_raw = 0.0
    revisit_penalty = 0.0
    unreachable_penalty = 0.0
    revisit_count = 0
    unreachable_count = 0

    for k in range(K):
        t = 0.0
        prev_type = 'uav'
        prev_idx = k

        for action in routes[k]:
            action = int(action)
            if 0 <= action < N:
                task_idx = action
                if visited_count[task_idx] >= 1:
                    revisit_count += 1
                    revisit_penalty += infeas_penalty
                    continue

                key1 = (prev_type, prev_idx, 'task_entry', task_idx)
                key2 = ('task_entry', task_idx, 'task_exit', task_idx)
                if key1 not in T or key2 not in T:
                    unreachable_count += 1
                    unreachable_penalty += infeas_penalty
                    continue

                ft1, e1 = T[key1]
                ft2, e2 = T[key2]
                if not np.isfinite(ft1) or not np.isfinite(ft2):
                    unreachable_count += 1
                    unreachable_penalty += infeas_penalty
                    continue

                srv = float(env.tasks_info[task_idx, 6])
                tw_e = float(env.tasks_info[task_idx, 7])
                tw_l = float(env.tasks_info[task_idx, 8])
                priority = (
                    float(env.tasks_info[task_idx, 10])
                    if env.tasks_info.shape[1] > 10 else 1.0
                )

                arrival = t + float(ft1)
                tw_penalty_total += compute_tw_penalty(arrival, tw_e, tw_l, priority, cfg)
                path_cost_total += (float(ft1) + float(ft2)) * p_fly

                e_total = float(e1) + float(e2) + srv * p_hov
                battery[k] -= e_total
                if battery[k] < -1e-9:
                    energy_deficit_raw += -battery[k]
                    battery[k] = 0.0

                t = arrival + float(ft2) + srv
                visited_count[task_idx] += 1
                prev_type = 'task_exit'
                prev_idx = task_idx

            elif N <= action < N + M:
                station_idx = action - N
                key = (prev_type, prev_idx, 'station', station_idx)
                if key not in T:
                    unreachable_count += 1
                    unreachable_penalty += infeas_penalty
                    continue

                ft, e_fly = T[key]
                if not np.isfinite(ft):
                    unreachable_count += 1
                    unreachable_penalty += infeas_penalty
                    continue

                t += float(ft)
                path_cost_total += float(ft) * p_fly
                battery[k] -= float(e_fly)
                if battery[k] < -1e-9:
                    energy_deficit_raw += -battery[k]
                    battery[k] = 0.0

                charge_t = 0.5 * max_battery / max(charge_rate, 1e-6)
                t += charge_t
                battery[k] = max_battery
                prev_type = 'station'
                prev_idx = station_idx

            else:
                unreachable_count += 1
                unreachable_penalty += infeas_penalty

        completion_times[k] = t

    makespan = float(completion_times.max()) if K > 0 else 0.0
    route_time_proxy = [float(x) for x in completion_times.tolist()]
    route_time_mean_proxy = float(np.mean(completion_times)) if K > 0 else 0.0
    route_time_std_proxy = float(np.std(completion_times)) if K > 1 else 0.0
    max_route_time_proxy = makespan
    tail_proxy = max(0.0, max_route_time_proxy - route_time_mean_proxy)
    tail_align_weight = float(
        env.cfg.get('W_TAIL_ALIGN', env.cfg.get('W_MAKESPAN', 0.05))
    )
    horizon_overflow = max(0.0, makespan - max_episode_time)
    horizon_penalty = horizon_violation_coef * horizon_overflow

    unfinished = int((visited_count == 0).sum())
    miss_penalty_soft_total = unfinished * miss_pen_soft
    miss_penalty_feasible_total = (
        unfinished * infeas_penalty if force_complete else miss_penalty_soft_total
    )
    energy_penalty = energy_violation_coef * energy_deficit_raw

    foj_soft = path_cost_total + tw_penalty_total + miss_penalty_soft_total
    foj_feasible_base = (
        path_cost_total
        + tw_penalty_total
        + miss_penalty_feasible_total
        + energy_penalty
        + revisit_penalty
        + unreachable_penalty
        + horizon_penalty
    )
    foj_tail_penalty = tail_align_weight * makespan
    foj_aligned = foj_feasible_base + foj_tail_penalty

    feasible = (
        unfinished == 0
        and revisit_count == 0
        and unreachable_count == 0
        and energy_deficit_raw <= 1e-9
        and horizon_overflow <= 1e-9
    )

    selected_cost = foj_feasible_base if strict else foj_soft
    selected_miss_penalty = miss_penalty_feasible_total if strict else miss_penalty_soft_total

    breakdown = {
        'foj': selected_cost,
        'foj_soft': foj_soft,
        'foj_feasible_cost': foj_feasible_base,
        'foj_feasible_base': foj_feasible_base,
        'foj_tail_penalty': foj_tail_penalty,
        'foj_aligned': foj_aligned,
        'foj_tail_align_weight': tail_align_weight,
        'foj_path_cost': path_cost_total,
        'foj_tw_penalty': tw_penalty_total,
        'foj_miss_penalty': miss_penalty_soft_total,
        'foj_miss_penalty_feasible': miss_penalty_feasible_total,
        'foj_energy_deficit_raw': energy_deficit_raw,
        'foj_energy_penalty': energy_penalty,
        'foj_revisit_penalty': revisit_penalty,
        'foj_revisit_count': revisit_count,
        'foj_unreachable_penalty': unreachable_penalty,
        'foj_unreachable_count': unreachable_count,
        'foj_horizon_penalty': horizon_penalty,
        'foj_horizon_overflow': horizon_overflow,
        'foj_feasible': feasible,
        'foj_makespan': makespan,
        'foj_unfinished': unfinished,
        'route_time_proxy': route_time_proxy,
        'route_time_mean_proxy': route_time_mean_proxy,
        'route_time_std_proxy': route_time_std_proxy,
        'max_route_time_proxy': max_route_time_proxy,
        'tail_proxy': tail_proxy,
        'flight_cost_total': path_cost_total,
        'late_total': tw_penalty_total,
        'miss_penalty': selected_miss_penalty,
        'soft_miss_penalty': miss_penalty_soft_total,
        'feasible_miss_penalty': miss_penalty_feasible_total,
        'energy_violation': energy_deficit_raw,
        'revisit_penalty': revisit_penalty,
        'unreachable_penalty': unreachable_penalty,
        'horizon_penalty': horizon_penalty,
        'makespan': makespan,
        'unfinished': unfinished,
    }

    if return_breakdown:
        return selected_cost, breakdown
    return selected_cost


def quick_evaluate_routes(
    env,
    routes: List[List[int]],
    T: Dict[tuple, Tuple[float, float]],
    return_breakdown: bool = False,
    strict: bool = False,
) -> float:
    """给定每架 UAV 的动作序列，估算总成本（越小越好）。"""
    return evaluate_routes_static(
        env,
        routes,
        T=T,
        strict=strict,
        return_breakdown=return_breakdown,
    )


def _advance_route_executor_clock(env, new_tau: float):
    """按指定时刻推进环境时钟，不依赖 current_uav / mask。"""
    env.tau = max(float(env.tau), float(new_tau))

    for k in range(env.K):
        if env.uav_free_time[k] <= env.tau + 1e-6:
            tid = int(env.uav_assigned_task[k])
            if tid >= 0 and not env.task_done[tid]:
                env.task_done[tid] = True
                env.task_status[tid] = 2
            env.uav_assigned_task[k] = -1

    if env.lower_solver is not None:
        env.lower_solver.advance_clock(env.tau)
    env._refresh_dynamic_status()


def _apply_terminal_miss_penalty(env, total_reward: float) -> float:
    missed = int((~env.task_done).sum())
    return float(total_reward) + missed * float(env.cfg['TASK_PENALTY_MISS'])


def _execute_route_action(env, uav_idx: int, action: int) -> Tuple[float, bool, str]:
    """直接按 route 语义执行动作，不经过 env.step / mask。"""
    if not (0 <= int(action) < env.N + env.M):
        return 0.0, False, 'action_out_of_range'

    prev_free = float(env.uav_free_time[uav_idx])

    if 0 <= int(action) < env.N:
        task_idx = int(action)
        if bool(env.task_assigned[task_idx]) or bool(env.task_done[task_idx]):
            return 0.0, False, 'task_already_assigned'

        reward = float(env._assign_task(uav_idx, task_idx))
        if getattr(env, 'last_execution_failure', None):
            return reward, False, env.last_execution_failure['reason']
        assigned_ok = bool(env.task_assigned[task_idx])
        progressed = float(env.uav_free_time[uav_idx]) > prev_free + 1e-9
        if not assigned_ok or not progressed:
            return reward, False, 'task_assignment_failed'
        return reward, True, ''

    station_idx = int(action) - env.N
    if not (0 <= station_idx < env.M):
        return 0.0, False, 'station_out_of_range'

    reward = float(env._fly_to_station(uav_idx, station_idx))
    if getattr(env, 'last_execution_failure', None):
        return reward, False, env.last_execution_failure['reason']
    progressed = float(env.uav_free_time[uav_idx]) > prev_free + 1e-9
    if not progressed:
        station_pos = np.asarray(env.stations_info[station_idx, :3], dtype=np.float64)
        at_station = float(np.linalg.norm(env.uav_pos[uav_idx] - station_pos)) <= 1e-6
        full_battery = float(env.uav_battery[uav_idx]) >= float(env.cfg['MAX_BATTERY']) - 1e-6
        if at_station and full_battery:
            return reward, True, 'station_noop'
    if not progressed:
        return reward, False, 'station_dispatch_failed'
    return reward, True, ''


def execute_routes_in_env(
    env,
    routes: List[List[int]],
    seed: Optional[int] = None,
    verbose: bool = False,
    start_uav: int = 0,
    planning_priority: str = 'default',
    priority_seed: int = 31001,
    record_dispatch: bool = False,
) -> Dict:
    """
    直接执行 per-UAV 路由，不经过 env.step() 的在线 mask 决策接口。

    设计目的
    --------
    Gurobi / ALNS 输出的是离线 routes，而不是逐 step 在线策略。
    本执行器按 route 语义调度 UAV，并复用 env 内部的：
      - _assign_task / _fly_to_station
      - LowerSolver / SIPP
      - station queue / energy / service time
    """
    del verbose

    if seed is None:
        seed = getattr(env, '_last_seed', None)

    if seed is not None:
        env.reset(seed=seed, start_uav=start_uav)
    else:
        env.reset(start_uav=start_uav)

    K, N = env.K, env.N
    if planning_priority not in {'default', 'reverse_tie', 'deadline', 'random'}:
        raise ValueError(f'Unknown planning priority: {planning_priority}')
    # This RNG does not consume the environment's randomness.
    priority_rank = np.empty(K, dtype=int)
    priority_rank[np.random.default_rng(priority_seed).permutation(K)] = np.arange(K)
    dispatch_order = []
    next_idx = [0] * K
    actions_taken: List[int] = []
    total_reward = 0.0

    executor_status = 'ok'
    invalid_reason = ''
    first_invalid_route_step = None
    stopped_early = False

    max_dispatch = max(sum(len(r) for r in routes) + K + 8, 16)
    dispatches = 0

    while dispatches < max_dispatch:
        active_uavs = [k for k in range(K) if next_idx[k] < len(routes[k])]
        if not active_uavs:
            executor_status = 'routes_exhausted'
            stopped_early = not bool(env.task_assigned.all())
            break

        ready = [k for k in active_uavs if env.uav_free_time[k] <= env.tau + 1e-6]
        if not ready:
            event_uavs = [
                k for k in range(K)
                if next_idx[k] < len(routes[k]) or env.uav_free_time[k] > env.tau + 1e-6
            ]
            future_times = [
                float(env.uav_free_time[k]) for k in event_uavs
                if env.uav_free_time[k] > env.tau + 1e-6
            ]
            if not future_times:
                executor_status = 'scheduler_error'
                invalid_reason = 'no_future_event_for_active_routes'
                stopped_early = True
                break

            _advance_route_executor_clock(env, min(future_times))
            if env.tau >= float(env.cfg['MAX_EPISODE_TIME']):
                executor_status = 'timeout'
                stopped_early = True
                env.done = True
                break
            continue

        if planning_priority == 'default':
            cur = min(ready, key=lambda kk: (float(env.uav_free_time[kk]), kk))
        elif planning_priority == 'reverse_tie':
            cur = min(ready, key=lambda kk: (float(env.uav_free_time[kk]), -kk))
        elif planning_priority == 'deadline':
            def deadline_key(kk):
                next_task = next((int(a) for a in routes[kk][next_idx[kk]:]
                                  if 0 <= int(a) < N), None)
                deadline = float(env.tasks_info[next_task, 8]) if next_task is not None else float('inf')
                return deadline, float(env.uav_free_time[kk]), kk
            cur = min(ready, key=deadline_key)
        else:
            cur = min(ready, key=lambda kk: (int(priority_rank[kk]), float(env.uav_free_time[kk]), kk))
        if record_dispatch:
            dispatch_order.append(int(cur))
        env.current_uav = int(cur)
        route_pos = int(next_idx[cur])
        action = int(routes[cur][route_pos])
        next_idx[cur] += 1

        reward, valid, reason = _execute_route_action(env, cur, action)
        if not valid:
            executor_status = 'invalid_route'
            invalid_reason = reason
            first_invalid_route_step = {
                'uav_idx': int(cur),
                'route_pos': route_pos,
                'action': int(action),
            }
            stopped_early = True
            break

        actions_taken.append(int(action))
        total_reward += float(reward)
        dispatches += 1

        if bool(env.task_assigned.all()):
            env._finish_pending_assigned_tasks()
            env.done = True
            break

    if dispatches >= max_dispatch and executor_status == 'ok':
        executor_status = 'dispatch_limit'
        invalid_reason = 'max_dispatch_reached'
        stopped_early = True

    if executor_status in {'routes_exhausted', 'invalid_route', 'dispatch_limit'} and not env.done:
        env._finish_pending_assigned_tasks()
        env.done = True

    total_reward = _apply_terminal_miss_penalty(env, total_reward)

    wait_time_sum = 0.0
    n_fallback = 0
    conflict_exposure_count = 0
    if env.lower_solver is not None:
        for k in range(K):
            for seg in env.uav_flight_segments[k]:
                wait_time_sum += seg.get('wait_time', 0.0)
                if not seg.get('conflict_resolved', True):
                    n_fallback += 1
                conflict_exposure_count += int(seg.get('conflict_exposure_count', 0))

    planned_tasks = _count_planned_tasks(routes, N)
    executed_tasks = int(env.task_done.sum())

    return {
        'total_reward': float(total_reward),
        'makespan': float(env.tau),
        'tasks_done': executed_tasks,
        'tasks_total': int(N),
        'completion_rate': executed_tasks / max(N, 1),
        'steps': len(actions_taken),
        'actions': actions_taken,
        'wait_time_sum': float(wait_time_sum),
        'n_fallback': int(n_fallback),
        'conflict_exposure_count': int(conflict_exposure_count),
        'lower_solver_stats': env.lower_solver.stats() if env.lower_solver else None,
        'routes': routes,
        'executor_status': executor_status,
        **({'dispatch_order': dispatch_order} if record_dispatch else {}),
        'first_invalid_route_step': first_invalid_route_step,
        'invalid_reason': invalid_reason,
        'execution_failure': getattr(env, 'last_execution_failure', None),
        'planned_vs_executed_tasks': {
            'planned': int(planned_tasks),
            'executed': int(executed_tasks),
            'delta': int(planned_tasks - executed_tasks),
        },
        'stopped_early': bool(stopped_early),
    }


# =============================================================================
# 3. replay_routes_in_env  ★ 修了 seed 漏洞 ★
# =============================================================================

def replay_routes_in_env(
    env,
    routes: List[List[int]],
    seed: Optional[int] = None,
    verbose: bool = False,
    allow_unplanned_tasks: bool = False,
) -> Dict:
    """
    把每架 UAV 的动作序列在 env 里重放,统计真实指标(含下层 SIPP+ 拥堵效应)。

    ★ v2 关键变更: seed=None 时回退到 env._last_seed ★
    旧版: seed=None → env.reset() → 生成全新 scenario → Gurobi 解在错误场景评估
    新版: seed=None → 取 env._last_seed → env.reset(seed=原seed) → 同一场景

    ★ v3 关键变更: allow_unplanned_tasks=False（默认禁止补做）★
    旧版: 当路线耗尽时自动选择未计划的 legal task 执行，导致 done=20/20 可能是补出来的
    新版: allow_unplanned_tasks=False 时，路线耗尽即停止；=True 时保留原 fallback 行为
    """
    # ── 关键修复: 回退到 env._last_seed ──
    if seed is None:
        seed = getattr(env, '_last_seed', None)

    if seed is not None:
        state, mask = env.reset(seed=seed)
    else:
        state, mask = env.reset()

    K, N, M = env.K, env.N, env.M
    next_idx = [0] * K
    actions_taken: List[int] = []
    total_reward = 0.0
    routes_exhausted = False

    safety_counter = 0
    max_steps = (sum(len(r) for r in routes) + K) * 4 + 200

    while not env.done and safety_counter < max_steps:
        safety_counter += 1
        cur = env.current_uav

        action: Optional[int] = None
        if next_idx[cur] < len(routes[cur]):
            cand = int(routes[cur][next_idx[cur]])
            if 0 <= cand < N + M and bool(mask[cand]):
                action = cand
                next_idx[cur] += 1   # 只在成功执行后才推进指针
            else:
                # planned task/station 当前不可行：优先充电，不消费 planned 指针
                station_legal = np.where(mask[N:])[0]
                if len(station_legal) > 0:
                    action = N + int(station_legal[0])

        if action is None:
            # 检查是否所有 UAV 都已耗尽
            all_exhausted = all(
                next_idx[kk] >= len(routes[kk]) for kk in range(K)
            )
            if all_exhausted:
                if verbose:
                    print('[replay] all routes exhausted')
                routes_exhausted = True
                break

            # 当前 UAV 耗尽但其他还有：找合法 station 或 skip
            station_legal = np.where(mask[N:])[0]
            if len(station_legal) > 0:
                action = N + int(station_legal[0])
            elif allow_unplanned_tasks:
                any_legal = np.where(mask)[0]
                if len(any_legal) > 0:
                    action = int(any_legal[0])
                else:
                    if verbose:
                        print(f'[replay] UAV {cur} stuck, no legal action')
                    break
            else:
                if verbose:
                    print(f'[replay] UAV {cur} route exhausted, no unplanned tasks allowed')
                break

        state, reward, done, mask = env.step(action)
        actions_taken.append(action)
        total_reward += reward

    if routes_exhausted and not env.done:
        env._finish_pending_assigned_tasks()

    wait_time_sum = 0.0
    n_fallback = 0
    conflict_exposure_count = 0
    if env.lower_solver is not None:
        for k in range(K):
            for seg in env.uav_flight_segments[k]:
                wait_time_sum += seg.get('wait_time', 0.0)
                if not seg.get('conflict_resolved', True):
                    n_fallback += 1
                conflict_exposure_count += int(seg.get('conflict_exposure_count', 0))

    return {
        'total_reward':    float(total_reward),
        'makespan':        float(env.tau),
        'tasks_done':      int(env.task_done.sum()),
        'tasks_total':     int(N),
        'completion_rate': float(env.task_done.sum()) / max(N, 1),
        'steps':           len(actions_taken),
        'actions':         actions_taken,
        'wait_time_sum':   float(wait_time_sum),
        'n_fallback':      int(n_fallback),
        'conflict_exposure_count': int(conflict_exposure_count),
        'lower_solver_stats': env.lower_solver.stats() if env.lower_solver else None,
        'routes':          routes,
    }


# =============================================================================
# 4. extract_metrics / print_metrics (未变,保留兼容)
# =============================================================================

def extract_metrics(result: Dict) -> Dict[str, float]:
    """从 replay_routes_in_env 返回的 dict 提取统一对比指标(兼容老接口)。"""
    return {
        'reward':      result.get('total_reward', 0.0),
        'makespan':    result.get('makespan', float('inf')),
        'tasks_done':  result.get('tasks_done', 0),
        'tasks_total': result.get('tasks_total', 0),
        'completion':  result.get('completion_rate', 0.0),
        'wait_time':   result.get('wait_time_sum', 0.0),
        'n_fallback':  result.get('n_fallback', 0),
        'n_steps':     result.get('steps', 0),
    }


def print_metrics(name: str, metrics: Dict[str, float], runtime: float = 0.0):
    """漂亮打印一行指标(兼容老接口)。"""
    print(
        f'  [{name:<10s}] '
        f'reward={metrics["reward"]:8.2f}  '
        f'makespan={metrics["makespan"]:7.1f}  '
        f'tasks={metrics["tasks_done"]:3d}/{metrics["tasks_total"]:<3d}  '
        f'comp={metrics["completion"]*100:5.1f}%  '
        f'wait={metrics["wait_time"]:6.1f}  '
        f'fb={metrics["n_fallback"]:2d}  '
        f'time={runtime:6.2f}s'
    )


# =============================================================================
# 5. ★ 新增: 论文级横向对比指标 ★
# =============================================================================

def _corridor_execution_diagnostics(env) -> Dict:
    """Extract corridor-specific diagnostics for infrastructure experiments."""
    N = int(getattr(env, 'N', 0))
    required_side = np.asarray(
        getattr(env, 'task_required_side', np.full((N,), -1, dtype=np.int8))
    )
    required_edge_type = np.asarray(
        getattr(env, 'task_required_edge_type', np.array([''] * N, dtype=object)),
        dtype=object,
    )
    side_constrained = np.asarray(
        getattr(env, 'task_is_side_constrained', np.zeros((N,), dtype=np.int8))
    )

    left_task_count = int(np.sum(required_side == 0))
    right_task_count = int(np.sum(required_side == 1))

    reachable_nodes = set()
    component_id = {}
    try:
        import networkx as nx  # type: ignore

        G = env.planner.G
        station_nodes = {int(x) for x in getattr(env, 'station_node_ids', [])}
        for cid, comp in enumerate(nx.connected_components(G)):
            comp = set(comp)
            for node in comp:
                component_id[int(node)] = int(cid)
            if comp & station_nodes:
                reachable_nodes.update(comp)
    except Exception:
        reachable_nodes = set()
        component_id = {}

    side_unreachable_count = 0
    right_task_unreachable_count = 0
    task_graph_nodes = getattr(env, 'task_graph_nodes', None)
    if reachable_nodes and task_graph_nodes is not None:
        for tid in range(N):
            if int(side_constrained[tid]) <= 0:
                continue
            entry = int(task_graph_nodes[tid, 0])
            exit_ = int(task_graph_nodes[tid, 1])
            unreachable = (
                entry not in reachable_nodes
                or exit_ not in reachable_nodes
                or component_id.get(entry) != component_id.get(exit_)
            )
            if unreachable:
                side_unreachable_count += 1
                if int(required_side[tid]) == 1:
                    right_task_unreachable_count += 1

    cross_link_usage_count = 0
    portal_usage_count = 0
    inspection_side_time_left = 0.0
    inspection_side_time_right = 0.0
    realized_distance = 0.0
    completed_task_ids = set()
    side_mismatch_count = 0

    for segments in getattr(env, 'uav_flight_segments', []) or []:
        for segment in segments:
            task_idx = int(segment.get('task_idx', -1))
            if 0 <= task_idx < N:
                completed_task_ids.add(task_idx)

            phase2_types = []
            for phase_key in ('phase1', 'phase2'):
                phase = segment.get(phase_key) or {}
                edge_types = phase.get('edge_types') or []
                distances = phase.get('distances') or []
                times = phase.get('times') or []
                if phase_key == 'phase2':
                    phase2_types = [str(x) for x in edge_types]

                for edge_type, distance, t in zip(edge_types, distances, times):
                    et = str(edge_type)
                    realized_distance += float(distance)
                    if et == 'cross_link':
                        cross_link_usage_count += 1
                    elif et in {'ramp_up', 'ramp_down', 'terminal_channel'}:
                        portal_usage_count += 1
                    if et == 'insp_left':
                        inspection_side_time_left += float(t)
                    elif et == 'insp_right':
                        inspection_side_time_right += float(t)

            if 0 <= task_idx < N and not bool(segment.get('is_point_task', False)):
                expected = str(required_edge_type[task_idx])
                if expected in {'insp_left', 'insp_right'} and expected not in phase2_types:
                    side_mismatch_count += 1

    direct_service_distance = 0.0
    for tid in completed_task_ids:
        direct_service_distance += float(
            np.linalg.norm(env.tasks_info[tid, 3:6] - env.tasks_info[tid, 0:3])
        )
    detour_ratio = (
        float(realized_distance / direct_service_distance)
        if direct_service_distance > 1e-9 else float('nan')
    )
    side_unreachable_penalty = (
        float(side_unreachable_count)
        * float(env.cfg.get('SIDE_UNREACHABLE_PENALTY', 10000.0))
    )

    return {
        'left_task_count': left_task_count,
        'right_task_count': right_task_count,
        'side_unreachable_count': int(side_unreachable_count),
        'right_task_unreachable_count': int(right_task_unreachable_count),
        'side_mismatch_count': int(side_mismatch_count),
        'cross_link_usage_count': int(cross_link_usage_count),
        'portal_usage_count': int(portal_usage_count),
        'inspection_side_time_left': float(inspection_side_time_left),
        'inspection_side_time_right': float(inspection_side_time_right),
        'replay_realized_distance': float(realized_distance),
        'replay_service_direct_distance': float(direct_service_distance),
        'detour_ratio': detour_ratio,
        'side_unreachable_penalty': float(side_unreachable_penalty),
    }


def compute_enriched_metrics(env, total_reward: float) -> Dict:
    """
    从 env (episode 结束后) 抽取完整横向对比指标。
    DRL / Gurobi / ALNS / Greedy 共用同一个抽取器,保证公平。

    Parameters
    ----------
    env : JUTACSEnv (处于 episode 结束状态)
    total_reward : float (该 episode 的累计 reward)

    Returns
    -------
    dict, 含 18 个核心字段 + 若干辅助字段
    """
    N, K = env.N, env.K

    # ── 每任务到达/完工时间 ──
    task_finish = {}
    task_arrival = {}
    for k in range(K):
        for seg in env.uav_flight_segments[k]:
            tid = seg.get('task_idx', -1)
            if 0 <= tid < N:
                if seg.get('finish_time') is not None:
                    task_finish[tid] = float(seg['finish_time'])
                if seg.get('arrival_time') is not None:
                    task_arrival[tid] = float(seg['arrival_time'])

    # ── 迟到统计 ──
    total_lateness_sec = 0.0
    n_late = 0
    completed_priorities = 0.0
    for tid in range(N):
        if env.task_done[tid]:
            p = float(env.tasks_info[tid, 10]) if env.tasks_info.shape[1] > 10 else 1.0
            completed_priorities += p
            if tid in task_arrival:
                tw_l = float(env.tasks_info[tid, 8])
                lat = max(0.0, task_arrival[tid] - tw_l)
                total_lateness_sec += lat
                if lat > 1e-6:
                    n_late += 1

    done_count = int(env.task_done.sum())
    avg_lateness = total_lateness_sec / max(done_count, 1)

    # ── Energy / wait / fallback / 工作量均衡 ──
    total_energy = 0.0
    total_wait = 0.0
    n_fallback = 0
    conflict_exposure_count = 0
    tasks_per_uav = [0] * K
    flight_per_uav = [0.0] * K

    for k in range(K):
        for seg in env.uav_flight_segments[k]:
            total_energy += float(seg.get('energy', 0.0))
            total_wait += float(seg.get('wait_time', 0.0))
            if not seg.get('conflict_resolved', True):
                n_fallback += 1
            conflict_exposure_count += int(seg.get('conflict_exposure_count', 0))
            if seg.get('task_idx', -1) >= 0:
                tasks_per_uav[k] += 1
                flight_per_uav[k] += float(
                    seg.get('flight_time_1', 0.0) + seg.get('flight_time_2', 0.0))

    workload_std = float(np.std(tasks_per_uav)) if K > 1 else 0.0
    corridor_diag = _corridor_execution_diagnostics(env)

    return {
        # 基础
        'reward':              float(total_reward),
        'makespan':            float(env.tau),
        'tasks_done':          done_count,
        'tasks_total':         int(N),
        'completion':          done_count / max(N, 1),
        'n_missed':            int(N) - done_count,
        # 时间窗
        'total_lateness':      total_lateness_sec,
        'avg_lateness':        avg_lateness,
        'n_late':              n_late,
        # 能量 / 冲突
        'total_energy':        float(total_energy),
        'total_wait':          float(total_wait),
        'wait_time_sum':       float(total_wait),
        'n_fallback':          int(n_fallback),
        'conflict_exposure_count': int(conflict_exposure_count),
        # 加权完成
        'completed_priorities': completed_priorities,
        # 工作量
        'workload_std':        workload_std,
        'tasks_per_uav':       list(tasks_per_uav),
        'flight_time_per_uav': list(flight_per_uav),
        **corridor_diag,
    }


def _segment_phase_time(segment: Dict, phase_key: str) -> float:
    phase = segment.get(phase_key) or {}
    times = phase.get('times') or []
    try:
        return float(sum(float(x) for x in times))
    except (TypeError, ValueError):
        return 0.0


def compute_replay_cost_terms(env, sipp_result: Optional[Dict] = None) -> Dict:
    """Cost-only objective terms from the realized route/SIPP replay.

    This replay cost intentionally excludes battery deficit, time-window
    penalties, makespan/tail, and Big-M feasibility terms. It measures only the
    realized physical cost components requested for the paper table:
    external flight, internal inspection flight, hover, and missed tasks.
    """
    cfg = env.cfg
    p_fly = float(cfg.get('P_FLY', 1.0))
    p_hov = float(cfg.get('P_HOV', 0.0))
    miss_unit = abs(float(cfg.get('TASK_PENALTY_MISS', -20.0)))

    external_fly_time = 0.0
    internal_inspect_time = 0.0
    service_hover_time = 0.0
    wait_hover_time = 0.0
    task_wait_time = 0.0
    station_path_wait_time = 0.0
    station_queue_wait_time = 0.0
    charge_duration = 0.0
    task_segments = 0
    station_visits = 0

    for segments in env.uav_flight_segments:
        for segment in segments:
            task_idx = int(segment.get('task_idx', -1))
            wait_time = max(0.0, float(segment.get('wait_time', 0.0) or 0.0))

            if 0 <= task_idx < env.N:
                task_segments += 1
                task_wait_time += wait_time
                phase1_time = _segment_phase_time(segment, 'phase1')
                if phase1_time <= 0.0:
                    phase1_time = max(
                        0.0,
                        float(segment.get('flight_time_1', 0.0) or 0.0) - wait_time,
                    )
                service_time = max(0.0, float(segment.get('service_time', 0.0) or 0.0))
                phase2_time = _segment_phase_time(segment, 'phase2')
                if phase2_time <= 0.0:
                    phase2_time = max(
                        0.0,
                        float(segment.get('flight_time_2', 0.0) or 0.0) - service_time,
                    )
                external_fly_time += phase1_time
                internal_inspect_time += phase2_time
                service_hover_time += service_time
            else:
                station_visits += 1
                queue_wait = max(0.0, float(segment.get('queue_wait', 0.0) or 0.0))
                travel_wait = max(0.0, wait_time - queue_wait)
                station_path_wait_time += travel_wait
                station_queue_wait_time += min(wait_time, queue_wait)
                charge_duration += max(0.0, float(segment.get('charge_duration', 0.0) or 0.0))
                phase_time = _segment_phase_time(segment, 'phase1')
                if phase_time <= 0.0:
                    phase_time = max(
                        0.0,
                        float(segment.get('flight_time_1', 0.0) or 0.0) - travel_wait,
                    )
                external_fly_time += phase_time

    wait_hover_time = task_wait_time + station_path_wait_time + station_queue_wait_time

    tasks_done = (
        int(sipp_result.get('tasks_done', int(env.task_done.sum())))
        if sipp_result is not None else int(env.task_done.sum())
    )
    n_missed = max(0, int(env.N) - tasks_done)

    external_fly_cost = external_fly_time * p_fly
    internal_inspect_cost = internal_inspect_time * p_fly
    hover_cost = (service_hover_time + wait_hover_time) * p_hov
    miss_cost = n_missed * miss_unit
    replay_cost = external_fly_cost + internal_inspect_cost + hover_cost + miss_cost

    return {
        'FOJ_replay_cost': float(replay_cost),
        'replay_external_fly_cost': float(external_fly_cost),
        'replay_internal_inspect_cost': float(internal_inspect_cost),
        'replay_hover_cost': float(hover_cost),
        'replay_miss_cost': float(miss_cost),
        'replay_external_fly_time': float(external_fly_time),
        'replay_internal_inspect_time': float(internal_inspect_time),
        'replay_service_hover_time': float(service_hover_time),
        'replay_wait_hover_time': float(wait_hover_time),
        'replay_task_wait_time': float(task_wait_time),
        'replay_station_path_wait_time': float(station_path_wait_time),
        'replay_station_queue_wait_time': float(station_queue_wait_time),
        'replay_charge_duration': float(charge_duration),
        'replay_station_visits': int(station_visits),
        'replay_task_segments': int(task_segments),
        'replay_cost_n_missed': int(n_missed),
    }


def compute_J(metrics: Dict) -> float:
    """
    统一代价函数 J = -total_reward (越小越好)。

    为什么最公平:
      DRL 和 Gurobi(通过 replay_routes_in_env)都最终走 env.step(),
      env.step 内部按同一套物理模型(TASK_REWARD_BASE / TASK_PENALTY_LATE /
      WAIT_PENALTY_COEF / CONFLICT_FALLBACK_PENALTY / TASK_PENALTY_MISS +
      QUEUE_PENALTY)累加产生 total_reward。所以 J = -total_reward 完全等价于
      把 DRL reward 公式取反后应用到任意解上,不存在 Big-M 松弛偏差。
    """
    return -float(metrics.get('reward', 0.0))


# =============================================================================
# FOJ: Fixed Objective J — 静态路由层成本
# =============================================================================

def compute_FOJ(
    env,
    routes: List[List[int]],
    T: Optional[Dict] = None,
    strict_feasible: bool = False,
) -> Tuple[float, Dict]:
    """
    给定每架 UAV 的路线，计算 FOJ（Fixed Objective J）。

    strict_feasible=False:
        软 FOJ = path + time-window + miss
    strict_feasible=True:
        严格可行 FOJ = 软 FOJ + energy/revisit/unreachable/horizon 惩罚
    """
    return evaluate_routes_static(
        env,
        routes,
        T=T,
        strict=strict_feasible,
        return_breakdown=True,
    )


def compute_FOJ_feasible(
    env,
    routes: List[List[int]],
    T: Optional[Dict] = None,
) -> Tuple[float, Dict]:
    """严格可行版本 FOJ。"""
    return compute_FOJ(env, routes, T=T, strict_feasible=True)


def extract_routes_from_actions(env, actions: List[int]) -> List[List[int]]:
    """
    将 flat action list 转换为 per-UAV routes。

    Parameters
    ----------
    env     : JUTACSEnv (处于 episode 结束状态或运行中)
    actions : List[int]  每 step 选中的动作

    Returns
    -------
    routes : List[List[int]]  routes[k] = [task_id | station_id+N, ...]，含充电站动作
    """
    K = env.K
    routes: List[List[int]] = [[] for _ in range(K)]

    # 重建 episode 过程：逐 step 记录 current_uav
    # 需要一个新 env 实例来重放，因为 episode 已结束
    from env.jutacs_env import JUTACSEnv
    tmp_env = JUTACSEnv(env.cfg)
    tmp_env.reset(seed=int(env._last_seed) if hasattr(env, '_last_seed') else None)

    for action in actions:
        uav_idx = tmp_env.current_uav
        if 0 <= int(action) < tmp_env.N + tmp_env.M:
            routes[uav_idx].append(int(action))
        tmp_env.step(int(action))

    return routes


def print_comparison_row(method: str, metrics: Dict, runtime: float = 0.0,
                         extra: str = ''):
    """论文级横向对比单行打印（FOJ-only 版本）。"""
    foj = metrics.get('FOJ_aligned', metrics.get('FOJ', float('nan')))
    foj_base = metrics.get('FOJ_feasible_base', metrics.get('FOJ_feasible', float('nan')))
    foj_tail = metrics.get('foj_tail_penalty', 0.0)
    foj_path = metrics.get('foj_path_cost', float('nan'))
    foj_tw = metrics.get('foj_tw_penalty', float('nan'))
    foj_miss = metrics.get('foj_miss_penalty', float('nan'))
    makespan = metrics.get('makespan', float('nan'))
    done = metrics.get('tasks_done', 0)
    total = metrics.get('tasks_total', 0)
    completion = metrics.get('completion', 0.0)
    wait = metrics.get('total_wait', 0.0)
    fb = metrics.get('n_fallback', 0)

    print(
        f'  [{method:<8s}] '
        f'OBJ={foj:>10.1f}  '
        f'base={foj_base:>9.1f}  '
        f'tail={foj_tail:>8.1f}  '
        f'path={foj_path:>9.1f}  '
        f'tw={foj_tw:>8.1f}  '
        f'miss={foj_miss:>9.1f}  '
        f'mks={makespan:>7.0f}s  '
        f'done={done:>3d}/{total:<3d}({completion*100:>5.1f}%)  '
        f'wait={wait:>6.1f}s  '
        f'fb={fb:>2d}  '
        f't={runtime:>6.1f}s'
        f'{extra}'
    )


# =============================================================================
# 辅助函数：FOJ 在初始 fresh env 上计算
# =============================================================================

def unified_evaluate(
    env_cfg,
    seed,
    routes,
    verbose: bool = False,
    start_uav: int = 0,
    execution_mode: str = 'route',
):
    """统一评估管线：
    1. 计算软 FOJ 与严格可行 FOJ
    2. 通过动态执行器验证物理可行性
    3. 返回统一 schema
    """
    from env.jutacs_env import JUTACSEnv

    foj_soft, soft_bd = compute_foj_on_initial_env(
        env_cfg, seed, routes, start_uav=start_uav, strict_feasible=False
    )
    foj_feasible, feasible_bd = compute_foj_on_initial_env(
        env_cfg, seed, routes, start_uav=start_uav, strict_feasible=True
    )

    env = JUTACSEnv(env_cfg)
    env.reset(seed=seed, start_uav=start_uav)
    env._last_seed = seed
    if execution_mode == 'route':
        sipp_result = execute_routes_in_env(
            env,
            routes,
            seed=seed,
            verbose=verbose,
            start_uav=start_uav,
        )
    elif execution_mode == 'online':
        sipp_result = replay_routes_in_env(
            env,
            routes,
            seed=seed,
            verbose=verbose,
            allow_unplanned_tasks=False,
        )
    else:
        raise ValueError(f'unknown execution_mode: {execution_mode}')
    metrics = compute_enriched_metrics(env, sipp_result['total_reward'])
    replay_cost_terms = compute_replay_cost_terms(env, sipp_result)

    planned_tasks_done = _count_planned_tasks(routes, env_cfg['NUM_TASKS'])
    planned_completion = planned_tasks_done / max(env_cfg['NUM_TASKS'], 1)
    planned_n_missed = env_cfg['NUM_TASKS'] - planned_tasks_done

    result = {
        'FOJ': foj_soft,
        'FOJ_soft': foj_soft,
        'FOJ_feasible': foj_feasible,
        'FOJ_feasible_base': feasible_bd['foj_feasible_base'],
        'FOJ_aligned': feasible_bd['foj_aligned'],
        'foj_J': foj_soft,
        'foj_tail_penalty': feasible_bd['foj_tail_penalty'],
        'foj_path_cost': soft_bd['foj_path_cost'],
        'foj_tw_penalty': soft_bd['foj_tw_penalty'],
        'foj_miss_penalty': soft_bd['foj_miss_penalty'],
        'foj_miss_penalty_feasible': feasible_bd['foj_miss_penalty_feasible'],
        'foj_energy_penalty': feasible_bd['foj_energy_penalty'],
        'foj_energy_deficit_raw': feasible_bd['foj_energy_deficit_raw'],
        'foj_revisit_penalty': feasible_bd['foj_revisit_penalty'],
        'foj_unreachable_penalty': feasible_bd['foj_unreachable_penalty'],
        'foj_horizon_penalty': feasible_bd['foj_horizon_penalty'],
        'foj_horizon_overflow': feasible_bd['foj_horizon_overflow'],
        'foj_feasible': feasible_bd['foj_feasible'],
        'foj_makespan': soft_bd['foj_makespan'],
        'foj_unfinished': soft_bd['foj_unfinished'],
        'route_time_proxy': feasible_bd['route_time_proxy'],
        'route_time_mean_proxy': feasible_bd['route_time_mean_proxy'],
        'route_time_std_proxy': feasible_bd['route_time_std_proxy'],
        'max_route_time_proxy': feasible_bd['max_route_time_proxy'],
        'tail_proxy': feasible_bd['tail_proxy'],
        'planned_tasks_done': planned_tasks_done,
        'planned_completion': planned_completion,
        'planned_n_missed': planned_n_missed,
        'planned_executed_task_gap': planned_tasks_done - sipp_result['tasks_done'],
        'planned_executed_completion_gap': planned_completion - sipp_result['completion_rate'],
        'sipp_tasks_done': sipp_result['tasks_done'],
        'sipp_completion': sipp_result['completion_rate'],
        'sipp_makespan': sipp_result['makespan'],
        'sipp_wait': sipp_result['wait_time_sum'],
        'sipp_fallback': sipp_result['n_fallback'],
        'sipp_conflict_exposure_count': sipp_result.get('conflict_exposure_count', 0),
        'reward': metrics['reward'],
        'J_replay': compute_J(metrics),
        'executor_mode': execution_mode,
        'executor_status': sipp_result.get('executor_status', 'online_replay'),
        'first_invalid_route_step': sipp_result.get('first_invalid_route_step'),
        'invalid_reason': sipp_result.get('invalid_reason', ''),
        'planned_vs_executed_tasks': sipp_result.get('planned_vs_executed_tasks'),
        'stopped_early': bool(sipp_result.get('stopped_early', False)),
        **replay_cost_terms,
        **metrics,
    }

    result['makespan'] = result['sipp_makespan']
    result['completion'] = result['sipp_completion']
    result['tasks_done'] = result['sipp_tasks_done']
    result['tasks_total'] = int(env_cfg['NUM_TASKS'])
    result['n_missed'] = result['tasks_total'] - result['tasks_done']
    result['total_wait'] = result['sipp_wait']
    result['n_fallback'] = result['sipp_fallback']
    result['conflict_exposure_count'] = int(
        result.get('conflict_exposure_count', result.get('sipp_conflict_exposure_count', 0))
    )
    result['FOJ_replay_side_penalized'] = (
        float(result.get('FOJ_replay_cost', 0.0))
        + float(result.get('side_unreachable_penalty', 0.0))
    )
    return result


def compute_foj_on_initial_env(
    env_cfg,
    seed,
    routes,
    start_uav: int = 0,
    strict_feasible: bool = False,
):
    """在同 seed 的初始场景上计算 FOJ，避免 episode 结束后的 UAV 位置。

    问题：B0 修复
    precompute_cost_matrix(env) 会读 env.uav_pos 作为 UAV 起点。
    如果 env 已经跑完，uav_pos 是终局位置，FOJ 的 depot->first_task 成本错误。
    本函数创建一个新的 fresh env 用相同 seed，用其初始位置计算 T 和 FOJ。
    """
    from env.jutacs_env import JUTACSEnv
    env0 = JUTACSEnv(env_cfg)
    env0.reset(seed=seed, start_uav=start_uav)
    env0._last_seed = seed
    T0 = precompute_cost_matrix(env0)
    return compute_FOJ(env0, routes, T0, strict_feasible=strict_feasible)
