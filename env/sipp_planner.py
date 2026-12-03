# =============================================================================
# env/sipp_planner.py
# CTD-SIPP+ 框架的 Layer B —— 在 NetworkX 走廊图上做带预约表的 SIPP 寻路
#
# 设计要点：
#   1. 直接读取 MicroPlanner.G 的图结构与边属性 (time_weight, edge_type)
#   2. 状态 = (node, t_enter)；A* 搜索同时考虑空间和时间维
#   3. 允许在节点 hover 等待（产生 wait_time，由上层接入奖励）
#   4. 内置扩展数 / 等待时间硬上限，超时直接返回 None 触发兜底
#   5. commit 接口把成功路径登记进 ReservationTable
# =============================================================================

import heapq
import numpy as np
from typing import List, Optional, Tuple

from .reservation_table import ReservationTable


class SIPPPlanner:
    """
    Safe-Interval Path Planning over the static corridor graph.

    Parameters
    ----------
    planner   : env.micro_planner.MicroPlanner
        提供 NetworkX 图 G 和速度参数。
    rtable    : ReservationTable
        共享的连续时间预约表。
    config    : dict
        读取 SIPP_MAX_WAIT, SIPP_MAX_EXPAND 等参数。
    """

    def __init__(self, planner, rtable: ReservationTable, config: dict):
        self.planner = planner
        self.G = planner.G
        self.rtable = rtable
        self.cfg = config

        self.v_inspect = planner.v_inspect
        self.v_transit = planner.v_transit
        self.headway = rtable.headway

        self.max_wait = float(config.get('SIPP_MAX_WAIT', 60.0))
        self.max_expand = int(config.get('SIPP_MAX_EXPAND', 5000))

    # ─────────────────────────────────────────────────────────────────
    # 启发式
    # ─────────────────────────────────────────────────────────────────

    def _heuristic(self, n: int, goal: int) -> float:
        """直线距离 / 最大速度 — admissible 保证 A* 最优。"""
        p1 = self.G.nodes[n]['pos']
        p2 = self.G.nodes[goal]['pos']
        return float(np.linalg.norm(p1 - p2) / max(self.v_transit, 1e-6))

    # ─────────────────────────────────────────────────────────────────
    # 主入口：单段时空路径
    # ─────────────────────────────────────────────────────────────────

    def plan(
        self, start: int, goal: int, t_start: float
    ) -> Tuple[Optional[List[int]], Optional[List[float]],
               Optional[List[float]], float]:
        """
        从 start 节点在 t_start 时刻出发寻找到 goal 的时空可行最短路。

        Returns
        -------
        path_nodes  : list[int]   节点序列；失败返回 None
        depart_times: list[float] 每段边"开始通过"的时刻 (len = len(path_nodes)-1)
        edge_times  : list[float] 每段边的通过时长       (len = len(path_nodes)-1)
        finish_time : float       到达 goal 的最终时刻；失败返回 +inf
        """
        if start == goal:
            return [start], [], [], t_start

        # open: (f, tie, node, t_enter)
        open_heap: List[Tuple[float, int, int, float]] = []
        h0 = self._heuristic(start, goal)
        tie = 0
        heapq.heappush(open_heap, (h0 + t_start, tie, start, t_start))

        # node -> 已知最早到达时间
        best_time = {start: t_start}
        # node -> (prev_node, t_enter_prev, t_dep_prev, t_enter_self, edge_time_prev)
        parents: dict = {}

        expansions = 0

        while open_heap and expansions < self.max_expand:
            f, _, node, t_enter = heapq.heappop(open_heap)
            expansions += 1

            if node == goal:
                return self._reconstruct(parents, start, goal)

            if t_enter > best_time.get(node, float('inf')) + 1e-6:
                continue

            for nbr in self.G.neighbors(node):
                edata = self.G[node][nbr]
                edge_time = edata['time_weight']

                safe = self.rtable.query_edge_safe_intervals(
                    node, nbr, t_enter, edge_time
                )

                # 找首个能容纳整段 [t_dep, t_dep+edge_time] 的安全区间
                t_dep = None
                for (s, e) in safe:
                    if s - t_enter > self.max_wait:
                        break  # 等不起了
                    candidate = max(s, t_enter)
                    if candidate + edge_time <= e + 1e-6:
                        t_dep = candidate
                        break

                if t_dep is None:
                    continue

                t_arr = t_dep + edge_time
                if t_arr < best_time.get(nbr, float('inf')) - 1e-6:
                    best_time[nbr] = t_arr
                    parents[nbr] = (node, t_enter, t_dep, t_arr, edge_time)
                    h = self._heuristic(nbr, goal)
                    tie += 1
                    heapq.heappush(open_heap, (t_arr + h, tie, nbr, t_arr))

        # 失败：扩展耗尽 / open 空
        return None, None, None, float('inf')

    # ─────────────────────────────────────────────────────────────────
    # 路径重建
    # ─────────────────────────────────────────────────────────────────

    def _reconstruct(self, parents: dict, start: int, goal: int):
        """从 parents 字典回溯出 path / depart_times / edge_times。"""
        path = [goal]
        depart_times: List[float] = []
        edge_times: List[float] = []

        cur = goal
        while cur != start:
            prev, t_enter_prev, t_dep, t_arr, et = parents[cur]
            path.append(prev)
            depart_times.append(t_dep)
            edge_times.append(et)
            cur = prev

        path.reverse()
        depart_times.reverse()
        edge_times.reverse()
        finish_time = depart_times[-1] + edge_times[-1] if edge_times else 0.0
        return path, depart_times, edge_times, finish_time

    # ─────────────────────────────────────────────────────────────────
    # 提交：把成功路径登记进 ReservationTable
    # ─────────────────────────────────────────────────────────────────

    def commit(
        self,
        uav_id: int,
        path: List[int],
        depart_times: List[float],
        edge_times: List[float],
        t_start: float,
    ):
        """
        把整条 SIPP 路径登记进预约表。
        会自动识别"在节点等待"的片段并登记 node 占用，便于其他 UAV 感知。
        """
        prev_arrival = t_start
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            t_dep = depart_times[i]
            t_arr_next = t_dep + edge_times[i]

            # 节点等待登记（仅当确有等待）
            if t_dep > prev_arrival + 1e-6:
                self.rtable.reserve_node(uav_id, u, prev_arrival, t_dep)

            self.rtable.reserve_edge(uav_id, u, v, t_dep, t_arr_next)
            prev_arrival = t_arr_next
