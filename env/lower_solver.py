# =============================================================================
# env/lower_solver.py
# CTD-SIPP+ 框架的总入口 —— Layer C (Bounded Component Resolver) + 总调度
#
# 这是 jutacs_env.py 唯一需要直接交互的下层求解器对象。
#
# 公开接口：
#   reset()                                  episode 开始时清空预约表
#   plan_segment(uav_id, t_now, src, dst)    规划一段时空可行路径，返回 dict
#   cancel(uav_id)                           撤销该 UAV 全部预约（重分配时）
#   advance_clock(t_now)                     GC 过期预约
#   stats()                                  调试用统计
#
# 返回的 dict schema 与原 _assign_task 中 phase1/phase2 完全兼容，
# 因此 jutacs_env.py 的可视化、能耗计算几乎不用改。
# =============================================================================

import numpy as np
from typing import Dict, List, Optional

from .reservation_table import ReservationTable
from .sipp_planner import SIPPPlanner


class LowerSolver:
    """
    Corridor Time-Decoupled SIPP+ —— 下层多机避障求解器入口。

    设计原则
    --------
    * 增量式：每次只处理一个 UAV 的一段路径请求（贴合 SMDP）
    * SIPP-first：99% 的请求都在 SIPP 一次成功
    * Bounded fallback：SIPP 失败时尝试撤销 1 架阻挡 UAV 重规划，仍失败则降级
    * Schema 兼容：返回 dict 字段名与原 phase1/phase2 一致
    """

    def __init__(self, planner, config: dict):
        self.planner = planner
        self.cfg = config

        headway = float(config.get('CBS_HEADWAY', 2.0))
        self.rtable = ReservationTable(headway=headway)
        self.sipp = SIPPPlanner(planner, self.rtable, config)
        self.mode = str(config.get('CONFLICT_RESOLUTION_MODE', 'ctd_sipp')).lower()

        # uav_id -> 最近一次提交的 finish_time（component resolver 用）
        self._uav_finish: Dict[int, float] = {}
        # 统计
        self._n_calls = 0
        self._n_fallback = 0
        self._n_resolved_with_wait = 0
        self._conflict_exposure_count = 0

    # ─────────────────────────────────────────────────────────────────
    # episode 生命周期
    # ─────────────────────────────────────────────────────────────────

    def reset(self):
        self.rtable.reset()
        self._uav_finish.clear()
        self._n_calls = 0
        self._n_fallback = 0
        self._n_resolved_with_wait = 0
        self._conflict_exposure_count = 0

    def advance_clock(self, t_now: float):
        """SMDP 时钟推进时调用，回收过期预约。"""
        self.rtable.release_before(t_now)

    def cancel(self, uav_id: int):
        """撤销某 UAV 的全部预约（用于重分配场景）。"""
        self.rtable.release_uav(uav_id)
        self._uav_finish.pop(uav_id, None)

    # ─────────────────────────────────────────────────────────────────
    # 主入口
    # ─────────────────────────────────────────────────────────────────

    def plan_segment(
        self,
        uav_id: int,
        t_now: float,
        src_node: int,
        dst_node: int,
    ) -> Dict:
        """
        为 uav_id 在 t_now 时刻规划从 src_node 到 dst_node 的时空可行路径。

        Returns
        -------
        dict, 字段：
            feasible      : bool
            path_nodes    : List[int]
            edge_types    : List[str]
            distances     : List[float]
            times         : List[float]   每条边的通行时间
            depart_time   : float          == t_now （首段开始时刻）
            arrive_time   : float          到达 dst_node 的时刻
            wait_time     : float          因避让产生的额外等待（=arrive-t_now-Σtimes）
            conflict_resolved : bool       True=SIPP 一次成功；False=fallback
        """
        self._n_calls += 1

        # 同点直接返回
        if src_node == dst_node:
            self._uav_finish[uav_id] = t_now
            return self._empty_result(t_now)

        if self.mode in {'naive_astar', 'naive', 'disabled', 'off'}:
            return self._plan_naive_astar(uav_id, t_now, src_node, dst_node)

        # ── Layer B: SIPP 主路径 ──
        path, deps, ets, finish = self.sipp.plan(src_node, dst_node, t_now)

        # ── Layer C: SIPP 失败时的兜底 ──
        if path is None:
            return self._fallback_resolve(uav_id, t_now, src_node, dst_node)

        # 提交预约
        self.sipp.commit(uav_id, path, deps, ets, t_now)
        self._uav_finish[uav_id] = finish

        # 组装返回字段
        result = self._build_result(path, ets, t_now, finish)
        if result['wait_time'] > 0.5:
            self._n_resolved_with_wait += 1
        return result

    # ─────────────────────────────────────────────────────────────────
    # Layer C: 有界组件兜底
    # ─────────────────────────────────────────────────────────────────

    def _fallback_resolve(
        self, uav_id: int, t_now: float, src: int, dst: int
    ) -> Dict:
        """
        SIPP 失败 → 找出最可能"挡路"的一架其他 UAV，临时撤销其预约后重试 SIPP。
        若仍失败 → 退化为单机 A*（无避让），并返回 conflict_resolved=False。
        """
        self._n_fallback += 1

        # 候选阻挡者：finish_time 落在 [t_now, t_now + max_wait*2] 内的 UAV
        horizon = t_now + 2 * self.sipp.max_wait
        blockers = sorted(
            (uid for uid, ft in self._uav_finish.items()
             if uid != uav_id and t_now <= ft <= horizon),
            key=lambda u: self._uav_finish[u],
            reverse=True,  # 最近期的先撤
        )

        # 单点回滚 + 重试
        for blocker in blockers[:1]:  # 至多撤一架，避免雪崩
            saved = self._snapshot_uav(blocker)
            self.rtable.release_uav(blocker)

            path, deps, ets, finish = self.sipp.plan(src, dst, t_now)
            if path is not None:
                # 撤销成功 → 提交新方案，被撤的 UAV 由上层在下次决策时自然重规划
                self.sipp.commit(uav_id, path, deps, ets, t_now)
                self._uav_finish[uav_id] = finish
                self._uav_finish.pop(blocker, None)
                result = self._build_result(path, ets, t_now, finish)
                result['conflict_resolved'] = False  # 标记为有冲突
                result['conflict_exposure_count'] = 1
                self._conflict_exposure_count += 1
                return result

            # 没用，恢复
            self._restore_snapshot(blocker, saved)

        # 最终降级：纯单机 A*（不进预约表，避免脏数据）
        path, ft, _ = self.planner.find_fastest_path(src, dst)
        if not path:
            return {'feasible': False}

        edge_types, distances, times = [], [], []
        for i in range(len(path) - 1):
            ed = self.planner.G[path[i]][path[i + 1]]
            edge_types.append(ed['edge_type'])
            distances.append(ed['distance'])
            times.append(ed['time_weight'])

        # 仍然提交预约（best-effort），让后续 UAV 至少能感知它
        deps_fallback = [t_now]
        for et in times[:-1]:
            deps_fallback.append(deps_fallback[-1] + et)
        self.sipp.commit(uav_id, path, deps_fallback, times, t_now)
        self._uav_finish[uav_id] = t_now + sum(times)

        self._conflict_exposure_count += 1
        return {
            'feasible': True,
            'path_nodes': path,
            'edge_types': edge_types,
            'distances': distances,
            'times': times,
            'depart_time': t_now,
            'arrive_time': t_now + sum(times),
            'wait_time': 0.0,
            'conflict_resolved': False,
            'conflict_exposure_count': 1,
        }

    # ─────────────────────────────────────────────────────────────────
    # 内部工具
    # ─────────────────────────────────────────────────────────────────

    def _plan_naive_astar(
        self,
        uav_id: int,
        t_now: float,
        src: int,
        dst: int,
    ) -> Dict:
        """Plan the fastest path without waiting, while logging exposure."""
        path, ft, _ = self.planner.find_fastest_path(src, dst)
        if not path:
            return {'feasible': False}

        edge_types, distances, times = [], [], []
        for i in range(len(path) - 1):
            ed = self.planner.G[path[i]][path[i + 1]]
            edge_types.append(ed['edge_type'])
            distances.append(ed['distance'])
            times.append(ed['time_weight'])

        exposure = self._count_path_exposure(uav_id, path, times, t_now)
        deps = [float(t_now)]
        for et in times[:-1]:
            deps.append(deps[-1] + float(et))
        for idx in range(len(path) - 1):
            self.rtable.reserve_edge(
                uav_id,
                int(path[idx]),
                int(path[idx + 1]),
                float(deps[idx]),
                float(deps[idx] + times[idx]),
            )

        finish = float(t_now + sum(times))
        self._uav_finish[uav_id] = finish
        self._conflict_exposure_count += int(exposure)
        return {
            'feasible': True,
            'path_nodes': list(path),
            'edge_types': edge_types,
            'distances': distances,
            'times': list(times),
            'depart_time': float(t_now),
            'arrive_time': finish,
            'wait_time': 0.0,
            'conflict_resolved': exposure == 0,
            'conflict_exposure_count': int(exposure),
        }

    def _count_path_exposure(
        self,
        uav_id: int,
        path: List[int],
        times: List[float],
        t_now: float,
    ) -> int:
        exposure = 0
        cursor = float(t_now)
        headway = float(self.rtable.headway)
        for idx in range(len(path) - 1):
            u = int(path[idx])
            v = int(path[idx + 1])
            dur = float(times[idx])
            start = cursor
            end = cursor + dur
            for iv in self.rtable._edges.get((u, v), []):
                if iv.uav_id == uav_id:
                    continue
                same_dir_close = not (
                    end <= iv.t_in - 1e-6 or start >= iv.t_in + headway
                )
                if same_dir_close:
                    exposure += 1
            for iv in self.rtable._edges.get((v, u), []):
                if iv.uav_id == uav_id:
                    continue
                opposite_overlap = not (end <= iv.t_in or start >= iv.t_out)
                if opposite_overlap:
                    exposure += 1
            cursor = end
        return exposure

    def _snapshot_uav(self, uav_id: int) -> List:
        """快照某 UAV 在预约表中的所有占用，便于回滚。"""
        snap = []
        for kind, key in self.rtable._owner_index.get(uav_id, []):
            if kind == 'edge':
                u, v, t_in = key
                for iv in self.rtable._edges.get((u, v), []):
                    if iv.uav_id == uav_id and abs(iv.t_in - t_in) < 1e-9:
                        snap.append(('edge', u, v, iv.t_in, iv.t_out))
                        break
            else:
                node, t_in = key
                for iv in self.rtable._nodes.get(node, []):
                    if iv.uav_id == uav_id and abs(iv.t_in - t_in) < 1e-9:
                        snap.append(('node', node, iv.t_in, iv.t_out))
                        break
        return snap

    def _restore_snapshot(self, uav_id: int, snap: List):
        for entry in snap:
            if entry[0] == 'edge':
                _, u, v, t_in, t_out = entry
                self.rtable.reserve_edge(uav_id, u, v, t_in, t_out)
            else:
                _, node, t_in, t_out = entry
                self.rtable.reserve_node(uav_id, node, t_in, t_out)

    def _build_result(
        self,
        path: List[int],
        ets: List[float],
        t_now: float,
        finish: float,
    ) -> Dict:
        edge_types, distances = [], []
        for i in range(len(path) - 1):
            ed = self.planner.G[path[i]][path[i + 1]]
            edge_types.append(ed['edge_type'])
            distances.append(ed['distance'])

        nominal_time = float(sum(ets))
        actual_elapsed = finish - t_now
        wait_time = max(0.0, actual_elapsed - nominal_time)

        return {
            'feasible': True,
            'path_nodes': list(path),
            'edge_types': edge_types,
            'distances': distances,
            'times': list(ets),
            'depart_time': t_now,
            'arrive_time': finish,
            'wait_time': wait_time,
            'conflict_resolved': True,
            'conflict_exposure_count': 0,
        }

    def _empty_result(self, t_now: float) -> Dict:
        return {
            'feasible': True,
            'path_nodes': [],
            'edge_types': [],
            'distances': [],
            'times': [],
            'depart_time': t_now,
            'arrive_time': t_now,
            'wait_time': 0.0,
            'conflict_resolved': True,
            'conflict_exposure_count': 0,
        }

    # ─────────────────────────────────────────────────────────────────
    # 调试 / 监控
    # ─────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        st = self.rtable.stats()
        st.update({
            'n_calls': self._n_calls,
            'n_fallback': self._n_fallback,
            'fallback_rate': (self._n_fallback / max(self._n_calls, 1)),
            'n_resolved_with_wait': self._n_resolved_with_wait,
            'wait_rate': (self._n_resolved_with_wait / max(self._n_calls, 1)),
            'conflict_resolution_mode': self.mode,
            'conflict_exposure_count': self._conflict_exposure_count,
        })
        return st
    # 针对v4修改
    def predict_congestion(self, entry_node: int, t_now: float = None):
        """
        O(1) 拥堵预测 — 供上层状态空间使用。
        同时考虑节点占用 + 边占用，给出综合拥堵评分。

        Parameters
        ----------
        entry_node : int
            任务入口节点 ID
        t_now : float, optional
            当前时刻，默认为 self.cfg 中的模拟时间

        Returns
        -------
        wait_pred     : float  预测等待时间（秒）
        port_load     : float  端口负载比 [0, 1]
        feasibility   : float  可行性分数 [0, 1]
        """
        if t_now is None:
            t_now = 0.0

        rt = self.rtable
        # ── 节点占用（hover/wait）──
        node_intervals = rt._nodes.get(entry_node, [])
        node_wait = sum(max(0.0, iv.t_out - max(iv.t_in, t_now)) for iv in node_intervals)

        # ── 边占用（飞行段）—— 统计所有以 entry_node 为起点的边占用情况 ──
        # 找到所有以该节点为起点的飞行边
        edge_wait = 0.0
        edge_count = 0
        for (u, v), intervals in rt._edges.items():
            if u == entry_node:
                for iv in intervals:
                    overlap = max(0.0, iv.t_out - max(iv.t_in, t_now))
                    edge_wait += overlap
                    edge_count += 1

        # 综合等待时间（节点 + 边，权重 0.4:0.6，因为飞行占用更频繁）
        wait_pred = 0.4 * node_wait + 0.6 * edge_wait
        port_load = min(1.0, (len(node_intervals) + edge_count) / max(self.cfg.get('NUM_UAVS', 3), 1))
        max_wait = self.cfg.get('SIPP_MAX_WAIT', 60.0)
        feasibility = max(0.0, 1.0 - wait_pred / max_wait)

        return wait_pred, port_load, feasibility
