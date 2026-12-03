"""JUTACS corridor scheduling environment coupling macro task allocation with CTD-SIPP+."""

import numpy as np
from copy import deepcopy
from typing import Dict, List, Tuple, Optional

# from .scenario import generate_scenario
# from .scenario_env import ScenarioEnv
# from .micro_planner import MicroPlanner, astar_3d, compute_charge_time
from .scenario import generate_scenario
from .scenario_env import ScenarioEnv
from .micro_planner import MicroPlanner, astar_3d, compute_charge_time
from .lower_solver import LowerSolver   # ← 新增：CTD-SIPP+ 下层求解器
from core.objective_terms import compute_tw_penalty

class JUTACSEnv:
    """
    JUTACS 强化学习环境（Semi-MDP 框架）。

    动作空间
    --------
    0 ~ N-1    : 分配给第 i 个巡检任务
    N ~ N+M-1  : 飞往第 j 个充电基站

    状态空间（_build_state 输出，v2 格式）
    --------
    'tasks'       [N, 16]  任务特征（原 13 维 + 3 closed-loop）
    'stations'    [M,  7]  基站特征（原 5 维 + 2 closed-loop）
    'uavs'        [K, 11]  全队 UAV 特征
    'current_uav_idx' int  当前决策者编号
    """

    def __init__(self, config: dict):
        self.cfg = config
        self.N   = config['NUM_TASKS']
        self.M   = config['NUM_STATIONS']
        self.K   = config['NUM_UAVS']

        # episode 内变量（reset 时初始化）
        self.tau:             float      = 0.0
        self.tasks_info:      np.ndarray = None   # [N, 11]
        self.stations_info:   np.ndarray = None   # [M, 4]
        self.uav_pos:         np.ndarray = None   # [K, 3]
        self.uav_battery:     np.ndarray = None   # [K]
        self.uav_free_time:   np.ndarray = None   # [K]
        self.task_assigned:   np.ndarray = None   # [N] bool
        self.task_done:       np.ndarray = None   # [N] bool
        self.task_status:     np.ndarray = None   # [N] int: 0未分配 1执行中 2已完成
        self.uav_status:      np.ndarray = None   # [K] int: 0空闲 1忙碌
        self.uav_eta:         np.ndarray = None   # [K] 预计完成时刻
        self.station_queue_count: np.ndarray = None  # [M] 当前排队/充电数量
        self.uav_target_station: np.ndarray = None   # [K] 当前目标基站，-1 表示非充电任务
        self.station_release_times: List[List[float]] = []  # 每站已占用桩位释放时刻
        self.current_uav:     int        = 0
        self.done:            bool       = False

        # ── 新增：记录每架 UAV 当前正在执行的任务 ID（-1=无/充电中） ──
        self.uav_assigned_task: np.ndarray = None  # [K] int

        # ── 新增：记录每架 UAV 的完整飞行段（用于可视化连续轨迹）──
        # uav_flight_segments[k] = [
        #   {'start_pos': np.array, 'end_pos': np.array,
        #    'path_nodes': [...], 'edge_types': [...],
        #    'distances': [...], 'times': [...],
        #    'start_time': float, 'end_time': float,
        #    'is_point_task': bool, 'service_time': float},
        #   ...
        # ]
        self.uav_flight_segments: List[List[Dict]] = None

        # 走廊图（reset 时从 scenario 拿到）
        self.graph_nodes:     np.ndarray = None   # [V, 3]
        self.graph_edges:     list       = []     # [(src,dst,type), ...]
        self.task_node_ids:   np.ndarray = None   # [N, 2]
        self.task_graph_nodes: np.ndarray = None   # [N, 2]
        self.task_required_side: np.ndarray = None
        self.task_required_edge_type: np.ndarray = None
        self.task_line_ids: np.ndarray = None
        self.task_span_ids: np.ndarray = None
        self.task_is_side_constrained: np.ndarray = None
        self.station_node_ids:np.ndarray = None   # [M]
        self.planner:         Optional[MicroPlanner] = None
        self._component_id: Dict[int, int] = {}
        # 邻接表（节点→邻居节点列表），reset 时构建
        self._adj: Dict[int, List[int]]  = {}
        # OPT3: 走廊可达性缓存（每 episode 一次性计算，避免每步重复 BFS）
        self._reach_cache: np.ndarray = None  # [N] float32, 每任务是否与当前UAV可达

        self._rng = np.random.default_rng(config.get('SEED', 42))
        self.last_seed: Optional[int] = config.get('SEED', None)
                # ── CTD-SIPP+ 下层求解器（reset 时初始化）──
        self.lower_solver: Optional[LowerSolver] = None

        # ── v2 升级：新维度常量 ──
        self.TASK_FEAT_DIM    = 16   # 13 原维 + 3 closed-loop
        self.STATION_FEAT_DIM = 7    # 5 原维 + 2 closed-loop
        self.UAV_FEAT_DIM     = 11   # 全队 UAV 特征

    # ─────────────────────────────────────────────────────────────────────────
    # 公开接口
    # ─────────────────────────────────────────────────────────────────────────

    def reset(
        self, seed: Optional[int] = None, start_uav: int = 0
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """
        重置环境，返回初始 (state_dict, mask)。

        state_dict 键（v2 格式）
        -----------------------
        'tasks'    : [N, 16]
        'stations' : [M,  7]
        'uavs'     : [K, 11]
        'current_uav_idx': int
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.last_seed = int(seed)
        self._last_seed = seed if seed is not None else getattr(self, '_last_seed', None)

        # ── 通过 ScenarioEnv 获取经过扩列（tasks=[N,11], stations=[M,4]）且已验证的数据 ──
        scenario_env = ScenarioEnv(self.cfg, self._rng)

        self.tasks_info       = scenario_env.tasks_info        # [N, 11]
        self.stations_info    = scenario_env.stations_info     # [M, 4]
        self.uav_pos          = scenario_env.uav_init_pos.copy()   # [K, 3]
        self.uav_battery      = scenario_env.uav_init_battery.copy()  # [K]
        self.graph_nodes      = scenario_env.graph_nodes       # [V, 3]
        self.graph_edges      = scenario_env.graph_edges       # list
        self.task_node_ids    = scenario_env.task_node_ids     # [N, 2]
        self.task_graph_nodes = scenario_env.task_graph_nodes  # [N, 2] — 任务入口/出口图节点
        self.task_required_side = scenario_env.task_required_side
        self.task_required_edge_type = scenario_env.task_required_edge_type
        self.task_line_ids = scenario_env.task_line_ids
        self.task_span_ids = scenario_env.task_span_ids
        self.task_is_side_constrained = scenario_env.task_is_side_constrained
        self.station_node_ids = scenario_env.station_node_ids  # [M]

        # 直接复用 ScenarioEnv 里已经建好图的 planner
        self.planner = scenario_env.planner
        self._component_id = {}
        if self.planner is not None:
            try:
                import networkx as nx  # type: ignore

                for cid, comp in enumerate(nx.connected_components(self.planner.G)):
                    for node in comp:
                        self._component_id[int(node)] = int(cid)
            except Exception:
                self._component_id = {}
        # ── 初始化下层多机避障求解器（每个 episode 全新预约表）──
        self.lower_solver = LowerSolver(self.planner, self.cfg)
        self.lower_solver.reset()

        self.uav_free_time  = np.zeros(self.K, dtype=np.float32)
        self.task_assigned  = np.zeros(self.N, dtype=bool)
        self.task_done      = np.zeros(self.N, dtype=bool)
        self.task_status    = np.zeros(self.N, dtype=np.int8)
        self.uav_status     = np.zeros(self.K, dtype=np.int8)
        self.uav_eta        = np.zeros(self.K, dtype=np.float32)
        self.station_queue_count = np.zeros(self.M, dtype=np.int32)
        self.uav_target_station = np.full(self.K, -1, dtype=np.int32)
        self.uav_assigned_task  = np.full(self.K, -1, dtype=np.int32)  # ← 新增
        self.uav_flight_segments = [[] for _ in range(self.K)]  # ← 新增：飞行段记录
        self.station_release_times = [[] for _ in range(self.M)]
        self.last_execution_failure = None
        self.tau            = 0.0
        self.done           = False
        self.current_uav    = int(start_uav)

        # 构建邻接表（用于走廊相邻性计算）
        self._build_adjacency()
        self._refresh_dynamic_status()
        # OPT3: 初始化走廊可达性缓存（基于当前决策 UAV 的初始位置）
        init_uav_near = self._nearest_graph_node(self.uav_pos[self.current_uav]) \
                        if self.graph_nodes is not None else -1
        self._reach_cache = self._compute_all_reachable(init_uav_near, max_hops=3)

        return self._build_state(), self._build_mask()

    def step(
        self, action_idx: int
    ) -> Tuple[Dict[str, np.ndarray], float, bool, np.ndarray]:
        """执行动作，推进 SMDP 时钟，返回 (next_state, reward, done, next_mask)。"""
        assert not self.done, "Episode ended. Call reset() first."

        uav_idx = self.current_uav
        if action_idx < self.N:
            reward = self._assign_task(uav_idx, action_idx)
        else:
            reward = self._fly_to_station(uav_idx, action_idx - self.N)

        # ── 推进 SMDP 时钟（核心调度枢纽）──
        self._advance_time()
        self._refresh_dynamic_status()

        # ── 终止判断 ──
        # B3 修复：all_assigned 后需先推进时钟到所有 UAV 完工，才计算 missed
        all_assigned = bool(self.task_assigned.all())
        timeout = self.tau >= self.cfg['MAX_EPISODE_TIME']
        if all_assigned:
            self._finish_pending_assigned_tasks()
            self.done = True
        elif timeout:
            self.done = True
        if self.done:
            missed = int((~self.task_done).sum())
            reward += missed * self.cfg['TASK_PENALTY_MISS']

        return self._build_state(), float(reward), self.done, self._build_mask()

    # ─────────────────────────────────────────────────────────────────────────
    # 内部：走廊图辅助
    # ─────────────────────────────────────────────────────────────────────────

    def _build_adjacency(self):
        """从 graph_edges 构建无向邻接表 {node_idx: [neighbor, ...]}。"""
        adj: Dict[int, List[int]] = {}
        for src, dst, _ in self.graph_edges:
            adj.setdefault(src, []).append(dst)
            adj.setdefault(dst, []).append(src)
        self._adj = adj

    def _nearest_graph_node(self, pos: np.ndarray) -> int:
        """返回距离 pos 最近的走廊图节点索引。"""
        dists = np.linalg.norm(self.graph_nodes - pos, axis=1)
        return int(np.argmin(dists))

    def _compute_all_reachable(self, from_node: int, max_hops: int = 3) -> np.ndarray:
        """
        OPT3: 一次性 BFS 计算 from_node 到所有任务入口节点的可达性。
        返回 [N] float32 数组，1.0=可达，0.0=不可达。
        避免在 _build_state 中对每个任务单独调用 _corridor_reachable（O(N) 次 BFS）。
        """
        reachable = np.zeros(self.N, dtype=np.float32)
        if from_node < 0 or self._adj is None:
            return reachable
        visited = {from_node}
        frontier = [from_node]
        for _ in range(max_hops):
            next_f = []
            for n in frontier:
                for nb in self._adj.get(n, []):
                    if nb not in visited:
                        visited.add(nb)
                        next_f.append(nb)
            frontier = next_f
            if not frontier:
                break
        # 检查哪些任务的入口节点在 visited 集合中（优先用 task_graph_nodes）
        for i in range(self.N):
            entry_node = int(self.task_graph_nodes[i, 0])
            if entry_node in visited:
                reachable[i] = 1.0
        return reachable

    def _corridor_reachable(
        self, from_node: int, to_node: int, max_hops: int = 3
    ) -> bool:
        """
        BFS 判断两节点在 max_hops 步内是否可达。
        用于判断「当前UAV所在走廊」与「目标任务走廊」的相邻性，
        让 DRL 感知哪些任务可以沿走廊直飞，哪些需要先爬升干线再下降。
        """
        if from_node == to_node:
            return True
        visited = {from_node}
        frontier = [from_node]
        for _ in range(max_hops):
            next_f = []
            for n in frontier:
                for nb in self._adj.get(n, []):
                    if nb == to_node:
                        return True
                    if nb not in visited:
                        visited.add(nb)
                        next_f.append(nb)
            frontier = next_f
            if not frontier:
                break
        return False

    # ─────────────────────────────────────────────────────────────────────────
    # 内部：图A* 寻路封装（替代简化版 astar_3d）
    # ─────────────────────────────────────────────────────────────────────────

    def _graph_flight_cost(
        self, from_pos: np.ndarray, to_pos: np.ndarray,
        service_time: float = 0.0,
    ) -> Tuple[float, float]:
        """
        利用 MicroPlanner 的 NetworkX 图做 A* 寻路，计算飞行时间与能耗。
        如果图不可用或无路径，自动回退到直线估算 astar_3d。

        Returns
        -------
        flight_time : float (s)
        energy      : float (电量)
        """
        cfg = self.cfg
        if self.planner is not None and self.graph_nodes is not None:
            src_node = self._nearest_graph_node(from_pos)
            dst_node = self._nearest_graph_node(to_pos)
            path = []
            ft = float('inf')
            if self._component_id.get(src_node) == self._component_id.get(dst_node):
                path, ft, dist = self.planner.find_fastest_path(src_node, dst_node)

            if path and ft < float('inf'):
                # 加上服务时间（悬停巡检）
                energy = self.planner.calculate_energy(ft, hover_time=service_time)
                return ft + service_time, energy

        # 回退：直线估算
        _, ft, ht, energy = astar_3d(
            from_pos, to_pos,
            cfg['UAV_SPEED'], cfg['P_FLY'], cfg['P_HOV'],
            service_time=service_time,
        )
        return ft + ht, energy

    # ─────────────────────────────────────────────────────────────────────────
    # 内部：任务 / 基站执行逻辑
    # ─────────────────────────────────────────────────────────────────────────

    def _planning_snapshot(self):
        lower = self.lower_solver
        return (deepcopy(lower.rtable), dict(lower._uav_finish),
                (lower._n_calls, lower._n_fallback, lower._n_resolved_with_wait,
                 lower._conflict_exposure_count))

    def _restore_planning_snapshot(self, snapshot):
        table, finishes, counters = snapshot
        lower = self.lower_solver
        lower.rtable = table
        lower.sipp.rtable = table
        lower._uav_finish = finishes
        (lower._n_calls, lower._n_fallback, lower._n_resolved_with_wait,
         lower._conflict_exposure_count) = counters

    def _reject_energy_action(self, snapshot, uav_idx, action, required):
        available = float(self.uav_battery[uav_idx])
        self._restore_planning_snapshot(snapshot)
        self.last_execution_failure = {
            'reason': 'execution_energy_infeasible', 'uav_idx': int(uav_idx),
            'action': int(action), 'time': float(self.tau),
            'available_energy': available, 'required_energy': float(required),
            'energy_deficit': max(0.0, float(required) - available),
        }
        return float(self.cfg['TASK_PENALTY_MISS'])

    def _station_slot_records(self, station_idx):
        """One release record per charging slot (Algorithm 3, F_sh).

        Missing records mean a free slot (F_sh = 0). Records are never dropped
        based on an arrival time, so the capacity check stays valid even when
        visits are reserved out of arrival-time order.
        """
        cap = max(1, int(self.stations_info[station_idx, 3]))
        records = sorted(float(t) for t in self.station_release_times[station_idx])
        if len(records) > cap:
            records = records[-cap:]  # keep the latest (most restrictive) records
        return [0.0] * (cap - len(records)) + records

    def _preview_station_slot(self, station_idx, arrival_time):
        """Return (start, wait, remaining records) without changing the state.

        The slot with the smallest release record is selected; its record is
        removed from the returned list so that the caller can replace it with
        the new completion time.
        """
        records = self._station_slot_records(station_idx)
        earliest = records.pop(0)
        start_t = max(float(arrival_time), earliest)
        return start_t, start_t - float(arrival_time), records

    def _reserve_station_slot(
        self,
        station_idx: int,
        arrival_time: float,
        charge_time: float,
    ) -> Tuple[float, float, float]:
        """
        按站点容量为无人机预留充电桩位。

        Returns
        -------
        start_charge_time : float
        wait_time         : float
        finish_time       : float
        """
        start_t, wait_t, releases = self._preview_station_slot(station_idx, arrival_time)
        finish_t = start_t + charge_time
        releases.append(finish_t)
        self.station_release_times[station_idx] = releases
        return start_t, wait_t, finish_t

    def _refresh_dynamic_status(self):
        """同步维护动态状态向量（task/uav/queue）。"""
        self.task_status.fill(0)
        self.task_status[self.task_assigned & (~self.task_done)] = 1  # ← 修正：已分配但未完成=执行中
        self.task_status[self.task_done] = 2                          # ← 已完成

        self.uav_eta = self.uav_free_time.copy()
        self.uav_status = (self.uav_eta > self.tau + 1e-6).astype(np.int8)

        for j in range(self.M):
            # Count busy slots while maintaining explicit per-slot release records F_{sm}.
            self.station_queue_count[j] = sum(1 for t in self.station_release_times[j]
                                              if t > self.tau)

    def _assign_task(self, uav_idx: int, task_idx: int) -> float:
        """
        将任务分配给无人机。

        关键修正
        --------
        1. 使用图 A* 计算飞行时间/能耗（不再用直线 astar_3d）
        2. 任务标记为 assigned（执行中），而非立即 done
        3. 记录 uav_assigned_task，供 _advance_time 在 UAV 完工时标记 done
        4. 记录飞行段信息，供可视化生成连续轨迹
        """
        cfg   = self.cfg
        self.last_execution_failure = None
        planning_snapshot = self._planning_snapshot()
        task  = self.tasks_info[task_idx]
        entry, exit_ = task[0:3].copy(), task[3:6].copy()
        srv, tw_e, tw_l = float(task[6]), float(task[7]), float(task[8])
        priority = float(task[10]) if len(task) > 10 else 1.0

        # ── 判断是否为点状任务（悬停任务） ──
        is_point_task = float(np.linalg.norm(exit_ - entry)) < 1.0

        # # ── 阶段一：飞往任务入口 ──
        # ft1, e1 = self._graph_flight_cost(self.uav_pos[uav_idx], entry)

        # # ── 阶段二：执行巡检任务（entry → exit，含服务时间） ──
        # ft2, e2 = self._graph_flight_cost(entry, exit_, service_time=srv)

        # arrival_time  = self.tau + ft1
        # finish_time   = arrival_time + ft2  # ft2 已含 service_time
        # new_battery   = max(0.0, self.uav_battery[uav_idx] - (e1 + e2))

        # # ── 新增：记录飞行段信息（用于可视化）──
        # flight_segment = {
        #     'uav_idx': uav_idx,
        #     'task_idx': task_idx,
        #     'start_pos': self.uav_pos[uav_idx].copy(),
        #     'end_pos': exit_.copy(),
        #     'entry_pos': entry,
        #     'exit_pos': exit_,
        #     'is_point_task': is_point_task,
        #     'service_time': srv,
        #     'start_time': self.tau,
        #     'arrival_time': arrival_time,
        #     'finish_time': finish_time,
        #     'flight_time_1': ft1,
        #     'flight_time_2': ft2,
        #     'energy': e1 + e2,
        # }

        # # 获取详细路径信息用于可视化
        # if self.planner is not None and self.graph_nodes is not None:
        #     # 阶段一：当前位置 → entry
        #     src_node1 = self._nearest_graph_node(self.uav_pos[uav_idx])
        #     dst_node1 = self._nearest_graph_node(entry)
        #     path1, edge_types1, dists1, times1 = self.planner.find_path_with_details(src_node1, dst_node1)

        #     # 阶段二：entry → exit（任务执行走廊）
        #     src_node2 = self._nearest_graph_node(entry)
        #     dst_node2 = self._nearest_graph_node(exit_)
        #     path2, edge_types2, dists2, times2 = self.planner.find_path_with_details(src_node2, dst_node2)

        #     flight_segment['phase1'] = {
        #         'path_nodes': path1,
        #         'edge_types': edge_types1,
        #         'distances': dists1,
        #         'times': times1,
        #     }
        #     flight_segment['phase2'] = {
        #         'path_nodes': path2,
        #         'edge_types': edge_types2,
        #         'distances': dists2,
        #         'times': times2,
        #     }

        # self.uav_flight_segments[uav_idx].append(flight_segment)
        # ── 通过 CTD-SIPP+ 下层求解器规划两段路径 ──
        # 注意：这里相比旧版的最大变化是 plan_segment 会感知其他 UAV 的预约，
        #      返回的 arrive_time 已经包含了避让等待 (wait_time)。
        src_node1 = self._nearest_graph_node(self.uav_pos[uav_idx])
        dst_node1 = int(self.task_graph_nodes[task_idx, 0])  # entry 的图节点
        dst_node2 = int(self.task_graph_nodes[task_idx, 1])  # exit  的图节点

        # 阶段一：当前位置 → entry（transit/inspection 走廊上的避让寻路）
        seg1 = self.lower_solver.plan_segment(
            uav_idx, self.tau, src_node1, dst_node1
        )
        if not seg1.get('feasible', False):
            # 极端情况：图不连通；当前 UAV 该任务无法执行
            # 退化为大额惩罚 + 不更新状态
            self._restore_planning_snapshot(planning_snapshot)
            return float(cfg['TASK_PENALTY_MISS'])

        ft1   = seg1['arrive_time'] - seg1['depart_time']            # 含等待
        wait1 = seg1['wait_time']
        # 飞行能耗 = (实际时间 - 等待时间) * P_FLY + 等待 * P_HOV
        e1 = (ft1 - wait1) * cfg['P_FLY'] + wait1 * cfg['P_HOV']

        # 阶段二：entry → exit（点状任务两节点相同，下层会立即返回空段）
        seg2 = self.lower_solver.plan_segment(
            uav_idx, seg1['arrive_time'], dst_node1, dst_node2
        )
        if not seg2.get('feasible', False):
            self._restore_planning_snapshot(planning_snapshot)
            return float(cfg['TASK_PENALTY_MISS'])

        ft2_fly = seg2['arrive_time'] - seg2['depart_time']          # 不含 srv
        wait2   = seg2['wait_time']
        e2_fly  = (ft2_fly - wait2) * cfg['P_FLY'] + wait2 * cfg['P_HOV']

        # 服务时间悬停（点状/线状任务都适用，srv 已在 tasks_info 里）
        e_srv = srv * cfg['P_HOV']

        required_energy = float(e1 + e2_fly + e_srv)
        battery_before = float(self.uav_battery[uav_idx])
        if required_energy > battery_before + 1e-4:
            return self._reject_energy_action(planning_snapshot, uav_idx, task_idx, required_energy)

        arrival_time = seg1['arrive_time']
        finish_time  = seg2['arrive_time'] + srv
        new_battery  = max(0.0, self.uav_battery[uav_idx] - (e1 + e2_fly + e_srv))

        total_wait = wait1 + wait2
        conflict_exposure_count = int(seg1.get('conflict_exposure_count', 0)) + int(
            seg2.get('conflict_exposure_count', 0)
        )

        # ── 记录飞行段（schema 与旧版兼容） ──
        flight_segment = {
            'uav_idx':       uav_idx,
            'task_idx':      task_idx,
            'start_pos':     self.uav_pos[uav_idx].copy(),
            'end_pos':       exit_.copy(),
            'entry_pos':     entry,
            'exit_pos':      exit_,
            'is_point_task': is_point_task,
            'service_time':  srv,
            'start_time':    self.tau,
            'arrival_time':  arrival_time,
            'finish_time':   finish_time,
            'flight_time_1': ft1,
            'flight_time_2': ft2_fly + srv,
            'energy':        e1 + e2_fly + e_srv,
            'battery_before_action': battery_before,
            'battery_after_action': float(new_battery),
            # ── CTD-SIPP+ 新增字段 ──
            'wait_time':         total_wait,
            'conflict_resolved': seg1['conflict_resolved'] and seg2['conflict_resolved'],
            'conflict_exposure_count': conflict_exposure_count,
            # phase1/phase2 schema 完全保持不变，可视化代码 0 改动
            'phase1': {
                'path_nodes': seg1['path_nodes'],
                'edge_types': seg1['edge_types'],
                'distances':  seg1['distances'],
                'times':      seg1['times'],
            },
            'phase2': {
                'path_nodes': seg2['path_nodes'],
                'edge_types': seg2['edge_types'],
                'distances':  seg2['distances'],
                'times':      seg2['times'],
            },
        }
        self.uav_flight_segments[uav_idx].append(flight_segment)

        # ── 更新 UAV 状态 ──
        self.uav_pos[uav_idx]       = exit_.copy()
        self.uav_battery[uav_idx]   = new_battery
        self.uav_free_time[uav_idx] = finish_time
        self.uav_eta[uav_idx]       = finish_time
        self.uav_target_station[uav_idx] = -1
        self.uav_assigned_task[uav_idx]  = task_idx       # ← 记录正在执行的任务

        # ── 更新任务状态：标记为「已分配/执行中」而非立即完成 ──
        self.task_assigned[task_idx] = True
        self.task_status[task_idx]   = 1   # 1=执行中（非2=已完成）
        # 注意：task_done[task_idx] 此时保持 False，
        #       _advance_time 检测到该 UAV 完工时才设为 True

        # ── 计算即时奖励：与 benchmark FOJ 的时间窗/路径语义对齐 ──
        r = 0.0
        if arrival_time <= tw_l:
            r += cfg['TASK_REWARD_BASE'] * priority

        tw_penalty = compute_tw_penalty(arrival_time, tw_e, tw_l, priority, cfg)
        r += -tw_penalty

        # 路径成本 shaping（近似 FOJ path cost）
        fly_time_no_wait = max(0.0, ft1 - wait1) + max(0.0, ft2_fly - wait2)
        path_coef = cfg.get('TASK_PATH_COST_COEF', 0.0)
        r += -path_coef * fly_time_no_wait

        # 能耗 shaping（默认关）
        energy_coef = cfg.get('ENERGY_COST_COEF', 0.0)
        r += -energy_coef * (e1 + e2_fly + e_srv)

        # SIPP 等待与 fallback
        wait_coef = cfg.get('WAIT_PENALTY_COEF', 0.05)
        r += -wait_coef * total_wait
        if not flight_segment['conflict_resolved']:
            r += cfg.get('CONFLICT_FALLBACK_PENALTY', -2.0)
        return float(r)

    # def _fly_to_station(self, uav_idx: int, station_idx: int) -> float:
    #     cfg     = self.cfg
    #     station = self.stations_info[station_idx, :3]

    #     # 使用图 A* 计算飞行代价
    #     ft, energy = self._graph_flight_cost(self.uav_pos[uav_idx], station)

    #     arrive_t  = self.tau + ft
    #     bat_after_fly = max(0.0, self.uav_battery[uav_idx] - energy)
    def _fly_to_station(self, uav_idx: int, station_idx: int) -> float:
        cfg     = self.cfg
        self.last_execution_failure = None
        planning_snapshot = self._planning_snapshot()
        station = self.stations_info[station_idx, :3]
        start_pos = self.uav_pos[uav_idx].copy()
        battery_before_flight = float(self.uav_battery[uav_idx])

        # ── 通过下层求解器寻路（带避让）──
        src_node = self._nearest_graph_node(self.uav_pos[uav_idx])
        dst_node = int(self.station_node_ids[station_idx])
        seg = self.lower_solver.plan_segment(uav_idx, self.tau, src_node, dst_node)

        if not seg.get('feasible', False):
            # fallback: 直线
            ft, energy = self._graph_flight_cost(self.uav_pos[uav_idx], station)
            wait = 0.0
        else:
            ft = seg['arrive_time'] - seg['depart_time']
            wait = seg['wait_time']
            energy = (ft - wait) * cfg['P_FLY'] + wait * cfg['P_HOV']

        arrive_t  = self.tau + ft
        start_t, wait_t, _ = self._preview_station_slot(station_idx, arrive_t)
        hover_energy = wait_t * cfg['P_HOV']
        required_energy = float(energy + hover_energy)
        if required_energy > battery_before_flight + 1e-4:
            return self._reject_energy_action(planning_snapshot, uav_idx,
                                              self.N + station_idx, required_energy)
        bat_after_fly = max(0.0, battery_before_flight - energy)
        bat_after = max(0.0, battery_before_flight - required_energy)
        charge_t = compute_charge_time(bat_after, cfg['MAX_BATTERY'], cfg['CHARGE_RATE'])
        start_t, wait_t, finish_t = self._reserve_station_slot(station_idx, arrive_t, charge_t)
        charge_added = max(0.0, float(cfg['MAX_BATTERY']) - bat_after)

        flight_segment = {
            'uav_idx': uav_idx,
            'task_idx': -1,
            'station_idx': station_idx,
            'start_pos': start_pos,
            'end_pos': station.copy(),
            'service_time': 0.0,
            'start_time': self.tau,
            'arrival_time': arrive_t,
            'finish_time': finish_t,
            'flight_time_1': ft,
            'flight_time_2': 0.0,
            'energy': energy + hover_energy,
            'wait_time': wait + wait_t,
            'queue_wait': wait_t,
            'charge_start_time': start_t,
            'charge_finish_time': finish_t,
            'charge_duration': charge_t,
            'battery_before_flight': battery_before_flight,
            'battery_after_flight': float(bat_after_fly),
            'battery_before_charge': float(bat_after),
            'battery_after_charge': float(cfg['MAX_BATTERY']),
            'flight_energy': float(energy),
            'queue_hover_energy': float(hover_energy),
            'charge_energy_added': float(charge_added),
            'station_capacity': int(self.stations_info[station_idx, 3]),
            'conflict_resolved': bool(seg.get('conflict_resolved', False)) if seg.get('feasible', False) else False,
            'conflict_exposure_count': int(seg.get('conflict_exposure_count', 0)),
        }
        if seg.get('feasible', False):
            flight_segment['phase1'] = {
                'path_nodes': seg.get('path_nodes', []),
                'edge_types': seg.get('edge_types', []),
                'distances': seg.get('distances', []),
                'times': seg.get('times', []),
            }
        self.uav_flight_segments[uav_idx].append(flight_segment)

        self.uav_pos[uav_idx]       = station.copy()
        self.uav_battery[uav_idx]   = cfg['MAX_BATTERY']
        self.uav_free_time[uav_idx] = finish_t
        self.uav_eta[uav_idx]       = finish_t
        self.uav_target_station[uav_idx] = station_idx
        self.uav_assigned_task[uav_idx]  = -1   # 充电，无对应任务

        # 非线性悬停惩罚 + 飞行路径成本 shaping
        queue_coef = cfg.get('QUEUE_PENALTY_COEF', 1.0)
        queue_penalty = queue_coef * (hover_energy * (1.0 + wait_t / 120.0))
        station_path_coef = cfg.get('STATION_PATH_COST_COEF',
                                    cfg.get('TASK_PATH_COST_COEF', 0.0))
        fly_time_no_wait = max(0.0, ft - wait)
        return -float(queue_penalty + station_path_coef * fly_time_no_wait)

    def _advance_time(self) -> int:
        """
        SMDP 时钟推进核心。

        修正逻辑
        --------
        1. tau 只能前进，不能倒退 → max(tau, next_free_time)
        2. 当 UAV 完工时（tau >= uav_eta），标记其执行的任务为 done
        3. 选择下一个空闲的 UAV 作为决策主角
        """
        # ── Step 1: 找到最早完工的 UAV ──
        nxt = int(np.argmin(self.uav_free_time))
        new_tau = float(self.uav_free_time[nxt])

        # ── Step 2: tau 只增不减（防止时钟倒退） ──
        self.tau = max(self.tau, new_tau)

        # ── Step 3: 扫描所有 UAV，将已完工的任务标记为 done ──
        for k in range(self.K):
            if self.uav_free_time[k] <= self.tau + 1e-6:
                tid = self.uav_assigned_task[k]
                if tid >= 0 and not self.task_done[tid]:
                    self.task_done[tid]    = True
                    self.task_status[tid]  = 2   # 已完成
                self.uav_assigned_task[k] = -1   # 清除任务绑定

        self.current_uav = nxt

        # # ── OPT3: 当前 UAV 切换后，更新走廊可达性缓存 ──
        # uav_near = self._nearest_graph_node(self.uav_pos[nxt]) \
        #            if self.graph_nodes is not None else -1
        # self._reach_cache = self._compute_all_reachable(uav_near, max_hops=3)

        # return nxt
        # ── OPT3: 当前 UAV 切换后，更新走廊可达性缓存 ──
        uav_near = self._nearest_graph_node(self.uav_pos[nxt]) \
                   if self.graph_nodes is not None else -1
        self._reach_cache = self._compute_all_reachable(uav_near, max_hops=3)

        # ── CTD-SIPP+：推进下层时钟，回收过期预约 ──
        if self.lower_solver is not None:
            self.lower_solver.advance_clock(self.tau)

        return nxt

    def _finish_pending_assigned_tasks(self):
        """所有任务已 assigned 后，把时钟推进到所有 UAV 完工，并标记执行中任务完成。

        B3 修复：all_assigned 终止时不应把仍在执行中的任务计为 missed。
        本方法将时钟推进到最晚 UAV 完工，把执行中的任务标记为 done，
        确保 missed penalty 只统计真正未分配的任务。
        """
        if self.uav_free_time is None:
            return
        final_tau = float(np.max(self.uav_free_time))
        self.tau = max(float(self.tau), final_tau)
        for k in range(self.K):
            tid = int(self.uav_assigned_task[k])
            if tid >= 0 and not self.task_done[tid]:
                self.task_done[tid] = True
                self.task_status[tid] = 2
            self.uav_assigned_task[k] = -1
        if self.lower_solver is not None:
            self.lower_solver.advance_clock(self.tau)
        self._refresh_dynamic_status()

    # ─────────────────────────────────────────────────────────────────────────
    # 内部：状态构建（走廊感知版）
    # ─────────────────────────────────────────────────────────────────────────

    def _build_state(self) -> Dict[str, np.ndarray]:
        """
        构造状态字典（v2 格式）。

        'tasks' 特征维度 [N, 16]
        ─────────────────────────────────────────────────
        0-8   : 原始任务特征归一化（entry_xyz, exit_xyz, srv, tw_e, tw_l）
        9     : 是否已分配 (0/1)
        10    : 与当前 UAV 走廊相邻性 (0/1)，来自 _reach_cache
        11    : line_id 归一化（所属线路 / NUM_POWER_LINES，-1=未知）
        12    : priority（任务优先级权重，POINT=1.5, LINE=1.0）
        13    : wait_pred_seconds（预测等待时间，归一化）
        14    : port_load_ratio（端口负载比）
        15    : feasibility_score（可行性分数）

        'stations' [M, 7]
        ─────────────────────────────────────────────────
        0-2   : x, y, z（归一化）
        3     : capacity（归一化）
        4     : queue_utilization（当前排队/容量比）
        5     : eta_avail（队列最早释放时刻归一化）
        6     : reserved（全 0 占位）

        'uavs' [K, 11]
        ─────────────────────────────────────────────────
        每架 UAV：
        0-2   : pos_x/y/z 归一化
        3     : battery 归一化
        4     : status（0=空闲 1=忙碌）
        5     : free_time 归一化
        6     : 当前任务 ID（归一化）
        7-8   : 目标位置 xy 归一化（任务 exit 坐标或当前位置）
        9     : 目标 z（任务 exit 或当前）
        10    : is_current_uav（1=当前决策者，0=其他）
        """
        Lx, Ly, Lz = self.cfg['MAP_SIZE']
        max_time = self.cfg['MAX_EPISODE_TIME']
        max_bat  = self.cfg['MAX_BATTERY']
        max_srv  = self.cfg.get('MAX_FLIGHT_TIME',
                    self.cfg.get('TASK_SERVICE_TIME_RANGE', (10, 60))[1])
        max_tw   = self.cfg.get('MAX_FLIGHT_TIME',
                    self.cfg.get('TASK_TIME_WINDOW_RANGE', (0, 2400))[1])
        max_wait = self.cfg.get('SIPP_MAX_WAIT', 60.0)
        max_task_id = max(float(self.N), 1.0)

        cur_uav = self.current_uav

        # ── tasks [N, 16] ─────────────────────────────────────────────────────
        raw = self.tasks_info.copy()  # [N, 11]
        norm = np.zeros((self.N, 9), dtype=np.float32)
        norm[:, 0] = raw[:, 0] / Lx;  norm[:, 1] = raw[:, 1] / Ly
        norm[:, 2] = raw[:, 2] / Lz;  norm[:, 3] = raw[:, 3] / Lx
        norm[:, 4] = raw[:, 4] / Ly;  norm[:, 5] = raw[:, 5] / Lz
        norm[:, 6] = raw[:, 6] / max_srv
        norm[:, 7] = raw[:, 7] / max_tw
        norm[:, 8] = raw[:, 8] / max_tw

        assigned_feat = self.task_assigned.astype(np.float32).reshape(-1, 1)

        corridor_adj = self._reach_cache.copy().reshape(-1, 1) \
                        if self._reach_cache is not None else \
                        np.zeros((self.N, 1), dtype=np.float32)

        max_lines = max(float(self.cfg.get('NUM_POWER_LINES', 8)), 1.0)
        line_id_feat = np.clip(raw[:, 9:10] / max_lines, -1.0, 1.0)
        priority_feat = raw[:, 10:11]

        # ── action-aware 特征（D1）：替换 congestion，让网络直接看到"当前UAV→任务的距离/ETA/能耗"
        action_feat = np.zeros((self.N, 3), dtype=np.float32)
        use_action_feat = self.cfg.get('USE_ACTION_FEAT', True)
        use_closed_loop = self.cfg.get('USE_CLOSED_LOOP', False)

        if use_action_feat:
            cur_pos = self.uav_pos[cur_uav]
            for i in range(self.N):
                if self.task_assigned[i]:
                    continue
                entry_node = int(self.task_graph_nodes[i, 0])
                exit_node  = int(self.task_graph_nodes[i, 1])
                entry  = self.graph_nodes[entry_node]
                exit_  = self.graph_nodes[exit_node]
                srv    = float(self.tasks_info[i, 6])
                tw_e   = float(self.tasks_info[i, 7])
                tw_l   = float(self.tasks_info[i, 8])

                ft1, e1 = self._graph_flight_cost(cur_pos, entry)
                ft2, e2 = self._graph_flight_cost(entry, exit_, service_time=srv)

                if not np.isfinite(ft1): ft1 = max_time
                if not np.isfinite(ft2): ft2 = max_time
                if not np.isfinite(e1):  e1  = max_bat
                if not np.isfinite(e2):  e2  = max_bat

                eta = self.tau + ft1
                tw_span = max(tw_l - tw_e, 1e-6)

                action_feat[i, 0] = np.clip(ft1 / max_time, 0.0, 1.0)                     # travel time ratio
                action_feat[i, 1] = np.clip((tw_l - eta) / tw_span, -2.0, 2.0) / 2.0   # slack ratio
                action_feat[i, 2] = np.clip((e1 + e2) / max_bat, 0.0, 2.0) / 2.0        # energy ratio

        elif use_closed_loop and self.lower_solver is not None:
            for i in range(self.N):
                entry_node = int(self.task_graph_nodes[i, 0])
                wp, pl, fs = self._predict_task_congestion(entry_node)
                action_feat[i, 0] = wp / max_wait
                action_feat[i, 1] = pl
                action_feat[i, 2] = fs

        tasks_feat = np.concatenate(
            [norm, assigned_feat, corridor_adj, line_id_feat, priority_feat, action_feat],
            axis=1
        ).astype(np.float32)  # [N, 16]

        # ── stations [M, 7]（D2：坐标归一化 + eta_avail=0 + 当前UAV→station飞行时间）──
        sta_info = self.stations_info.copy().astype(np.float32)

        sta_norm = np.zeros((self.M, 4), dtype=np.float32)
        sta_norm[:, 0] = sta_info[:, 0] / Lx
        sta_norm[:, 1] = sta_info[:, 1] / Ly
        sta_norm[:, 2] = sta_info[:, 2] / Lz
        sta_cap_raw = np.maximum(sta_info[:, 3:4], 1.0)
        sta_norm[:, 3:4] = np.clip(sta_cap_raw / max(float(self.K), 1.0), 0.0, 1.0)

        sta_queue_util = np.clip(
            self.station_queue_count.astype(np.float32).reshape(-1, 1) / sta_cap_raw,
            0.0, 2.0,
        )

        # 空闲站点 eta_avail = 0；有队列时才写释放时刻归一化
        eta_avail = np.zeros((self.M, 1), dtype=np.float32)
        for j in range(self.M):
            releases = [t for t in self.station_release_times[j] if t > self.tau]
            if releases:
                eta_avail[j, 0] = np.clip(min(releases) / max_time, 0.0, 1.0)

        # 当前 UAV 到各 station 的飞行时间（替换原来全0的 reserved）
        sta_rel = np.zeros((self.M, 1), dtype=np.float32)
        cur_pos_sta = self.uav_pos[cur_uav]
        for j in range(self.M):
            sta_pos = self.stations_info[j, :3]
            ft, _ = self._graph_flight_cost(cur_pos_sta, sta_pos)
            if not np.isfinite(ft):
                ft = max_time
            sta_rel[j, 0] = np.clip(ft / max_time, 0.0, 1.0)

        stations_feat = np.concatenate(
            [sta_norm, sta_queue_util, eta_avail, sta_rel], axis=1
        ).astype(np.float32)  # [M, 7]

        # ── uavs [K, 11] ─────────────────────────────────────────────────────
        uavs_feat = np.zeros((self.K, 11), dtype=np.float32)
        cur_pos = self.uav_pos[cur_uav]  # [3] — 当前 UAV 位置，用于目标坐标

        for k in range(self.K):
            uavs_feat[k, 0] = self.uav_pos[k, 0] / Lx
            uavs_feat[k, 1] = self.uav_pos[k, 1] / Ly
            uavs_feat[k, 2] = self.uav_pos[k, 2] / Lz
            uavs_feat[k, 3] = self.uav_battery[k] / max_bat
            uavs_feat[k, 4] = float(self.uav_status[k])   # 0=空闲 1=忙碌
            uavs_feat[k, 5] = self.uav_free_time[k] / max_time
            uavs_feat[k, 6] = float(self.uav_assigned_task[k]) / max_task_id

            # 目标位置：如果正在执行任务则用任务 exit 坐标，否则用当前位置
            if self.uav_assigned_task[k] >= 0:
                tid = int(self.uav_assigned_task[k])
                exit_node = int(self.task_graph_nodes[tid, 1])
                tgt = self.graph_nodes[exit_node]
            else:
                tgt = self.uav_pos[k]
            uavs_feat[k, 7] = tgt[0] / Lx
            uavs_feat[k, 8] = tgt[1] / Ly
            uavs_feat[k, 9] = tgt[2] / Lz

            uavs_feat[k, 10] = 1.0 if k == cur_uav else 0.0
        legacy_uav = np.array([
        self.uav_pos[cur_uav, 0] / Lx,
        self.uav_pos[cur_uav, 1] / Ly,
        self.uav_pos[cur_uav, 2] / Lz,
        self.uav_battery[cur_uav] / max_bat,
        float(self.task_done.sum()) / max(self.N, 1),        # done_ratio
        self.tau / max_time,                                 # tau_norm
        1.0 if self.uav_status[cur_uav] == 0 else 0.0,      # free_flag
        ], dtype=np.float32)
        return {
            'tasks':    tasks_feat,         # [N,16]
            'stations': stations_feat,      # [M,7]
            'uavs':     uavs_feat,          # [K,11]
            'current_uav_idx': cur_uav,     # int

            # V1 兼容字段：专供旧 CAMT 使用
            'legacy_uav': legacy_uav,       # [7]
        }
    
        # return {
        #     'tasks':    tasks_feat,         # [N, 16]
        #     'stations': stations_feat,       # [M,  7]
        #     'uavs':     uavs_feat,           # [K, 11]
        #     'current_uav_idx': cur_uav,      # int
        # }

    # def _predict_task_congestion(self, entry_node: int):
    #     """
    #     O(1) 拥堵预测：从下层 reservation table 直接读，不真的跑 SIPP。
    #     返回 (wait_pred_seconds, port_load_ratio, feasibility_score).
    #     """
    #     rt = self.lower_solver.rtable
    #     intervals = rt._nodes.get(entry_node, [])
    #     wait_pred = sum(max(0.0, iv.t_out - max(iv.t_in, self.tau)) for iv in intervals)
    #     port_load = min(1.0, len(intervals) / max(self.K, 1))
    #     max_wait = self.cfg.get('SIPP_MAX_WAIT', 60.0)
    #     feasibility = max(0.0, 1.0 - wait_pred / max_wait)
    #     return wait_pred, port_load, feasibility
    def _predict_task_congestion(self, entry_node: int):
        """
        闭环拥堵预测：委托给下层 LowerSolver 的公开 API。
        同时考虑节点占用 + 边占用，给出综合拥堵评分。
        """
        wp, pl, fs = self.lower_solver.predict_congestion(entry_node, t_now=self.tau)
        return wp, pl, fs

    # ─────────────────────────────────────────────────────────────────────────
    # 内部：动作掩码（走廊感知版）
    # ─────────────────────────────────────────────────────────────────────────

    def _build_mask(self) -> np.ndarray:
        """
        合法动作掩码 [N+M]，True = 可选。

        任务合法条件
        ------------
        1. 尚未分配
        2. 飞往任务 + 执行 + 飞回最近基站后，剩余电量 >= 0

        基站合法条件
        ------------
        电量低于阈值，或所有任务均不可达时开放；最终保底全开。
        """
        cfg     = self.cfg
        uav_idx = self.current_uav
        mask    = np.zeros(self.N + self.M, dtype=bool)

        for i in range(self.N):
            if self.task_assigned[i]:
                continue
            # 优先用 task_graph_nodes 对应的图节点坐标
            entry_node = int(self.task_graph_nodes[i, 0])
            exit_node  = int(self.task_graph_nodes[i, 1])
            entry = self.graph_nodes[entry_node]
            exit_  = self.graph_nodes[exit_node]
            srv    = float(self.tasks_info[i, 6])

            # 使用图 A* 计算能耗
            # 注意：_graph_flight_cost 的 e2 包含飞行能耗(ft2*P_FLY) + 悬停能耗(srv*P_HOV)，
            #       但回程 e_return 只含飞行能耗，两者量纲不一致。
            #       正确做法：总能耗 = 飞行能耗(e1 + e2_flight) + 悬停能耗(srv*P_HOV) + 返航飞行能耗
            ft1, e1 = self._graph_flight_cost(self.uav_pos[uav_idx], entry)
            ft2, e2 = self._graph_flight_cost(entry, exit_, service_time=srv)

            # 从 exit 回到最近基站的能耗，使用图代价而不是直线下界，
            # 避免 mask 把图上绕行较大的任务误判为“还能回站”。
            e_return = float('inf')
            for sta_pos in self.stations_info[:, :3]:
                _ft_ret, e_ret = self._graph_flight_cost(exit_, sta_pos)
                e_return = min(e_return, float(e_ret))
            if not np.isfinite(e_return):
                e_return = float('inf')

            # 剥离 e2 中的悬停能耗，只保留飞行部分；再叠加上单独的悬停能耗
            e2_flight = e2 - srv * cfg['P_HOV']
            if self.uav_battery[uav_idx] >= e1 + e2_flight + srv * cfg['P_HOV'] + e_return:
                mask[i] = True

        # 基站掩码
        sta_cap = self.stations_info[:, 3].astype(int)
        sta_occ = self.station_queue_count.astype(int)

        low_bat = self.uav_battery[uav_idx] < cfg['LOW_BATTERY_TH']
        no_task = not mask[:self.N].any()
        if low_bat or no_task:
            for j in range(self.M):
                if sta_occ[j] < sta_cap[j]:
                    mask[self.N + j] = True
        if not mask.any():
            mask[self.N:] = True   # 最终保底

        return mask

    # ─────────────────────────────────────────────────────────────────────────
    # 可视化辅助：生成连续飞行轨迹
    # ─────────────────────────────────────────────────────────────────────────

    def get_continuous_trajectory(self, uav_idx: int, dt: float = 1.0) -> List[Dict]:
        """
        根据已记录的飞行段生成连续飞行轨迹点。

        Parameters
        ----------
        uav_idx  : 无人机索引
        dt       : 时间采样间隔 (秒)

        Returns
        -------
        List[Dict], 每个元素包含:
            'pos': 3D位置 (np.array)
            't': 时间戳 (秒)
            'edge_type': 当前所在走廊类型
            'segment_idx': 所属飞行段索引
            'phase': 1=飞向任务, 2=执行任务, 'hover'=悬停中
            'is_point_task': 是否点状��务
        """
        trajectory = []
        segments = self.uav_flight_segments[uav_idx]

        for seg_idx, seg in enumerate(segments):
            start_time = seg['start_time']
            current_time = start_time

            # 阶段一：从起点飞往 entry
            if 'phase1' in seg:
                phase1 = seg['phase1']
                path_nodes = phase1['path_nodes']
                edge_types = phase1['edge_types']
                distances = phase1['distances']
                times = phase1['times']

                # 计算每段的速度
                speeds = []
                for et in edge_types:
                    if 'insp' in et:
                        speeds.append(self.cfg.get('V_INSPECT_SPEED', 5.0))
                    else:
                        speeds.append(self.cfg.get('V_TRANSIT_SPEED', 15.0))

                # 添加起点
                if path_nodes:
                    trajectory.append({
                        'pos': self.graph_nodes[path_nodes[0]].copy(),
                        't': current_time,
                        'edge_type': edge_types[0] if edge_types else None,
                        'segment_idx': seg_idx,
                        'phase': 1,
                        'is_point_task': seg['is_point_task'],
                    })

                    # 沿路径插值
                    for i, (dist, t_seg) in enumerate(zip(distances, times)):
                        speed = speeds[i]
                        seg_duration = t_seg
                        num_samples = max(2, int(seg_duration / dt) + 1)

                        src_pos = self.graph_nodes[path_nodes[i]]
                        dst_pos = self.graph_nodes[path_nodes[i + 1]]
                        direction = dst_pos - src_pos

                        for j in range(1, num_samples + 1):
                            alpha = j / num_samples
                            pos = src_pos + direction * alpha
                            t = current_time + alpha * seg_duration

                            trajectory.append({
                                'pos': pos,
                                't': t,
                                'edge_type': edge_types[i],
                                'segment_idx': seg_idx,
                                'phase': 1,
                                'is_point_task': seg['is_point_task'],
                            })

                        current_time += seg_duration

            # 点状任务：添加悬停阶段
            if seg['is_point_task']:
                service_time = seg['service_time']
                num_hover = max(1, int(service_time / dt) + 1)
                hover_pos = seg['entry_pos'].copy()

                for i in range(num_hover):
                    t = current_time + i * dt
                    trajectory.append({
                        'pos': hover_pos.copy(),
                        't': t,
                        'edge_type': 'hover',
                        'segment_idx': seg_idx,
                        'phase': 'hover',
                        'is_point_task': True,
                    })

                current_time += service_time

            # 阶段二：从 entry 飞往 exit（线状任务执行）
            if 'phase2' in seg and not seg['is_point_task']:
                phase2 = seg['phase2']
                path_nodes = phase2['path_nodes']
                edge_types = phase2['edge_types']
                distances = phase2['distances']
                times = phase2['times']

                speeds = []
                for et in edge_types:
                    if 'insp' in et:
                        speeds.append(self.cfg.get('V_INSPECT_SPEED', 5.0))
                    else:
                        speeds.append(self.cfg.get('V_TRANSIT_SPEED', 15.0))

                for i, (dist, t_seg) in enumerate(zip(distances, times)):
                    speed = speeds[i]
                    seg_duration = t_seg
                    num_samples = max(2, int(seg_duration / dt) + 1)

                    src_pos = self.graph_nodes[path_nodes[i]]
                    dst_pos = self.graph_nodes[path_nodes[i + 1]]
                    direction = dst_pos - src_pos

                    for j in range(1, num_samples + 1):
                        alpha = j / num_samples
                        pos = src_pos + direction * alpha
                        t = current_time + alpha * seg_duration

                        trajectory.append({
                            'pos': pos,
                            't': t,
                            'edge_type': edge_types[i],
                            'segment_idx': seg_idx,
                            'phase': 2,
                            'is_point_task': seg['is_point_task'],
                        })

                    current_time += seg_duration

        # 按时间排序
        trajectory.sort(key=lambda x: x['t'])
        return trajectory

    def get_all_uav_trajectories(self, dt: float = 1.0) -> Dict[int, List[Dict]]:
        """获取所有无人机的连续轨迹"""
        return {k: self.get_continuous_trajectory(k, dt) for k in range(self.K)}
