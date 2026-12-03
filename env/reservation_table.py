# =============================================================================
# env/reservation_table.py
# 连续时间预约表 — CTD-SIPP+ 框架的 Layer A
#
# 职责：
#   1. 为每条有向边维护 [t_in, t_out] 时间区间列表
#   2. 为关键节点（portal/station/task entry）维护占用区间列表
#   3. 提供 O(log n) 的安全区间查询，供 SIPP 调用
#   4. 提供按 UAV 撤销 / 按时间 GC 接口
#
# 冲突模型：
#   (1) 同向追尾：边(u,v)上若已有 t_lead 进入，后到 UAV 必须 >= t_lead + headway
#   (2) 对头：(u,v)的占用区间不能与 (v,u)的占用区间任何重叠
# =============================================================================

import bisect
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(order=True)
class _Interval:
    """单条占用区间。按 t_in 排序以便 bisect 维护有序列表。"""
    t_in: float
    t_out: float = field(compare=False)
    uav_id: int = field(compare=False)


class ReservationTable:
    """
    连续时间多机时空预约表。

    Parameters
    ----------
    headway : float
        同向追尾最小间隔（秒），默认 2.0s。物理含义：两架同向 UAV 进入同一条边
        的时间差不能小于 headway，避免在连续介质里追尾。
    """

    def __init__(self, headway: float = 2.0):
        self.headway = float(headway)
        # 有向边 (u,v) -> 排序的占用区间列表
        self._edges: Dict[Tuple[int, int], List[_Interval]] = {}
        # 节点 v -> 排序的占用区间列表（用于 hover/wait 跟踪）
        self._nodes: Dict[int, List[_Interval]] = {}
        # uav_id -> [(kind, key), ...]   用于 release_uav 时快速定位
        self._owner_index: Dict[int, List[Tuple[str, tuple]]] = {}

    # ─────────────────────────────────────────────────────────────────
    # 查询接口（SIPP 主调用入口）
    # ─────────────────────────────────────────────────────────────────

    def query_edge_safe_intervals(
        self, u: int, v: int, t_min: float, duration: float
    ) -> List[Tuple[float, float]]:
        """
        返回有向边 (u,v) 上、时间不早于 t_min 的所有可入区间。

        UAV 在 t_dep ∈ [s, e] 进入该边后会占用 [t_dep, t_dep+duration]。
        返回的区间已经考虑了同向追尾 + 对头两种冲突。

        Returns
        -------
        List of (start, end) 区间，按时间升序，最后一段以 +inf 结尾。
        """
        same_dir = self._edges.get((u, v), [])
        opp_dir = self._edges.get((v, u), [])

        if not same_dir and not opp_dir:
            return [(t_min, float('inf'))]

        forbidden: List[Tuple[float, float]] = []

        # ── 同向追尾：若已有 leader 在 t_lead 进入，follower 必须 >= t_lead+headway ──
        # 翻译成"禁止入场区间"：
        #   t_dep 落在 [t_lead - duration - 1e-6, t_lead + headway) 内时禁止
        # 解释：
        #   * 如果 t_dep + duration <= t_lead 则在 leader 之前到达（提前出场，安全）
        #   * 如果 t_dep >= t_lead + headway 则成为合法 follower
        #   * 之间的区间会导致追尾或非法插队，禁止
        for iv in same_dir:
            forbidden.append(
                (iv.t_in - duration - 1e-6, iv.t_in + self.headway)
            )

        # ── 对头：完全禁止与反向占用区间重叠 ──
        for iv in opp_dir:
            forbidden.append(
                (iv.t_in - duration - 1e-6, iv.t_out + self.headway)
            )

        # 合并禁区
        forbidden.sort()
        merged: List[List[float]] = [list(forbidden[0])]
        for s, e in forbidden[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])

        # 取补集，截断到 [t_min, +inf)
        safe: List[Tuple[float, float]] = []
        cursor = t_min
        for s, e in merged:
            if e <= cursor:
                continue
            if s > cursor:
                safe.append((cursor, s))
            cursor = max(cursor, e)
        safe.append((cursor, float('inf')))
        return safe

    def query_node_busy(self, node: int, t_in: float, t_out: float) -> bool:
        """
        节点 hover 占用查询：检查 [t_in, t_out] 区间内 node 是否被其他 UAV 占用。
        用于 SIPP 在节点等待时避免多机同点 hover 拥堵。
        """
        for iv in self._nodes.get(node, []):
            if iv.t_out <= t_in or iv.t_in >= t_out:
                continue
            return True
        return False

    # ─────────────────────────────────────────────────────────────────
    # 写入接口（SIPP commit 时调用）
    # ─────────────────────────────────────────────────────────────────

    def reserve_edge(
        self, uav_id: int, u: int, v: int, t_in: float, t_out: float
    ):
        """登记一段边占用。"""
        lst = self._edges.setdefault((u, v), [])
        bisect.insort(lst, _Interval(t_in, t_out, uav_id))
        self._owner_index.setdefault(uav_id, []).append(
            ('edge', (u, v, t_in))
        )

    def reserve_node(
        self, uav_id: int, node: int, t_in: float, t_out: float
    ):
        """登记一段节点 hover/wait 占用。"""
        if t_out <= t_in + 1e-9:
            return
        lst = self._nodes.setdefault(node, [])
        bisect.insort(lst, _Interval(t_in, t_out, uav_id))
        self._owner_index.setdefault(uav_id, []).append(
            ('node', (node, t_in))
        )

    # ─────────────────────────────────────────────────────────────────
    # 管理接口
    # ─────────────────────────────────────────────────────────────────

    def release_uav(self, uav_id: int):
        """
        撤销某架 UAV 的全部占用记录。
        在上层重新分配该 UAV 的任务、或 component resolver 临时撤销时调用。
        """
        for kind, key in self._owner_index.get(uav_id, []):
            if kind == 'edge':
                u, v, t_in = key
                lst = self._edges.get((u, v))
                if lst:
                    self._edges[(u, v)] = [
                        iv for iv in lst
                        if not (iv.uav_id == uav_id and abs(iv.t_in - t_in) < 1e-9)
                    ]
            else:
                node, t_in = key
                lst = self._nodes.get(node)
                if lst:
                    self._nodes[node] = [
                        iv for iv in lst
                        if not (iv.uav_id == uav_id and abs(iv.t_in - t_in) < 1e-9)
                    ]
        self._owner_index[uav_id] = []

    def release_before(self, t_now: float):
        """
        垃圾回收：删除所有完全在 t_now 之前结束的占用区间。
        每次 _advance_time 推进 SMDP 时钟时调用一次即可。
        """
        for k, lst in list(self._edges.items()):
            kept = [iv for iv in lst if iv.t_out > t_now]
            if kept:
                self._edges[k] = kept
            else:
                del self._edges[k]
        for k, lst in list(self._nodes.items()):
            kept = [iv for iv in lst if iv.t_out > t_now]
            if kept:
                self._nodes[k] = kept
            else:
                del self._nodes[k]
        # 同步清理 owner_index 中过期条目
        for uav_id in list(self._owner_index.keys()):
            self._owner_index[uav_id] = [
                (kind, key) for (kind, key) in self._owner_index[uav_id]
                if (kind == 'edge'
                    and any(iv.t_in == key[2] and iv.uav_id == uav_id
                            for iv in self._edges.get((key[0], key[1]), [])))
                or (kind == 'node'
                    and any(iv.t_in == key[1] and iv.uav_id == uav_id
                            for iv in self._nodes.get(key[0], [])))
            ]

    def reset(self):
        """完全清空 — 在 episode reset 时调用。"""
        self._edges.clear()
        self._nodes.clear()
        self._owner_index.clear()

    # ─────────────────────────────────────────────────────────────────
    # 调试 / 统计
    # ─────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        """返回当前预约表的规模统计。"""
        return {
            'n_edges_with_reservations': len(self._edges),
            'n_nodes_with_reservations': len(self._nodes),
            'n_total_edge_intervals': sum(len(v) for v in self._edges.values()),
            'n_total_node_intervals': sum(len(v) for v in self._nodes.values()),
            'n_uavs_tracked': len(self._owner_index),
        }
