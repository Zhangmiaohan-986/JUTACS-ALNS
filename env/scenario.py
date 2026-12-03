"""220-kV hierarchical low-altitude inspection corridor generator.

Constructs a parameterized 3D corridor-portal-station graph G(eta) with:
- Auxiliary station-access layer L0 (~25 m AGL)
- Dual-side inspection lanes I (~15 m above the highest line-equipment envelope)
- High-speed transit layer L1 (~100 m AGL, below the 120 m regulatory ceiling)
- Tower spans sampled from N(330, 40^2) m clipped to [260, 420] m
- Heterogeneous LINE (80%) and POINT (20%, 30 s hover) inspection tasks
"""

import numpy as np
import sys, os
from typing import Dict, List, Tuple

# ── sys.path: 让直接运行 python env/scenario.py 时能找到兄弟模块 ───────────────
_f = os.path.abspath(__file__)
_PROJECT = os.path.dirname(os.path.dirname(_f))    # .../JUTACS_Project/
_PARENT  = os.path.dirname(_PROJECT)               # .../coding/
if __name__ == '__main__':
    if _PARENT not in sys.path:
        sys.path.insert(0, _PARENT)
    if _PROJECT not in sys.path:
        sys.path.insert(0, _PROJECT)


# ══════════════════════════════════════════════════════════════════════════════
# 220kV 塔位序列生成器（按档距生长，替代均匀折点）
# ══════════════════════════════════════════════════════════════════════════════

def _sample_spans_for_length(
    rng,
    target_len: float,
    span_mean: float,
    span_std: float,
    span_clip: Tuple[float, float],
) -> List[float]:
    """根据目标长度采样档距序列。"""
    spans: List[float] = []
    cum = 0.0
    while True:
        span = float(np.clip(rng.normal(span_mean, span_std), *span_clip))
        if cum + span > target_len:
            remain = target_len - cum
            if len(spans) >= 2 and remain < span_clip[0] * 0.6:
                break
            span = float(np.clip(remain, *span_clip))
        spans.append(span)
        cum += span
        if cum >= target_len * 0.98:
            break
        if len(spans) > 80:
            break
    if len(spans) < 2:
        spans = [target_len * 0.5, target_len * 0.5]
    return spans


def _smooth_meander_offsets(
    rng,
    n_pts: int,
    amp_range: Tuple[float, float] = (35.0, 90.0),
    local_jitter: float = 5.0,
) -> np.ndarray:
    """
    生成沿线路方向的低频横向摆动：
    - 主体由 1~2 个低频正弦组成
    - 可叠加一个局部缓弯（高斯包）
    - 再叠加很小的局部噪声
    返回长度 n_pts 的横向偏移数组
    """
    s = np.linspace(0.0, 1.0, n_pts)

    # 低频主摆动
    amp1 = float(rng.uniform(*amp_range))
    freq1 = float(rng.uniform(0.6, 1.4))
    phase1 = float(rng.uniform(0, 2 * np.pi))
    offsets = amp1 * np.sin(2 * np.pi * freq1 * s + phase1)

    # 次级摆动
    amp2 = float(rng.uniform(0.25 * amp_range[0], 0.45 * amp_range[1]))
    freq2 = float(rng.uniform(1.4, 2.4))
    phase2 = float(rng.uniform(0, 2 * np.pi))
    offsets += 0.45 * amp2 * np.sin(2 * np.pi * freq2 * s + phase2)

    # 局部缓弯
    if rng.random() < 0.8:
        bend_center = float(rng.uniform(0.25, 0.75))
        bend_width = float(rng.uniform(0.10, 0.22))
        bend_amp = float(rng.uniform(-0.8 * amp_range[0], 0.8 * amp_range[1]))
        offsets += bend_amp * np.exp(-0.5 * ((s - bend_center) / bend_width) ** 2)

    # 小幅局部噪声
    offsets += rng.normal(0.0, local_jitter, size=n_pts)

    # 两端回到主方向附近
    offsets[0] = 0.0
    offsets[-1] *= 0.3

    return offsets.astype(np.float32)


def generate_tower_positions(
    rng,
    Lx: float,
    Ly: float,
    line_length_range: Tuple[float, float] = (3000, 8000),
    span_mean: float = 330.0,
    span_std: float = 40.0,
    span_clip: Tuple[float, float] = (260, 420),
    angle_std: float = 12.0,
    angle_clip: Tuple[float, float] = (-20, 20),
    line_idx: int = 0,
    num_lines: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    结构化"直线族 + 低频蜿蜒"线路生成器：
    - 偶数号线：总体水平
    - 奇数号线：总体垂直
    - 在线方向上加入连续、低频的横向偏摆
    """

    num_h = (num_lines + 1) // 2
    num_v = num_lines // 2

    is_horizontal = (line_idx % 2 == 0)
    margin_x = 0.08 * Lx
    margin_y = 0.08 * Ly

    if is_horizontal:
        slot = line_idx // 2
        ys = np.linspace(0.15 * Ly, 0.85 * Ly, max(num_h, 1))
        y0 = float(ys[min(slot, len(ys) - 1)])
        x0 = margin_x

        max_len = Lx - 2 * margin_x
        target_len = float(min(rng.uniform(*line_length_range), max_len))
        spans = _sample_spans_for_length(rng, target_len, span_mean, span_std, span_clip)

        z0 = float(rng.uniform(35, 55))
        n_pts = len(spans) + 1
        lateral_offsets = _smooth_meander_offsets(
            rng, n_pts,
            # amp_range=(30.0, 85.0),
            amp_range=(220.0, 320.0), #注意x左侧数据不要大于右侧数据

            local_jitter=5.0,
        )

        positions: List[List[float]] = [[x0, y0 + float(lateral_offsets[0]), z0]]
        x, z = x0, z0
        for i, span in enumerate(spans, start=1):
            x = x + float(span)
            y = y0 + float(lateral_offsets[i])
            z = z + float(rng.uniform(-1.2, 1.2))
            positions.append([x, y, z])

    else:
        slot = line_idx // 2
        xs = np.linspace(0.15 * Lx, 0.85 * Lx, max(num_v, 1))
        x0 = float(xs[min(slot, len(xs) - 1)])
        y0 = margin_y

        max_len = Ly - 2 * margin_y
        target_len = float(min(rng.uniform(*line_length_range), max_len))
        spans = _sample_spans_for_length(rng, target_len, span_mean, span_std, span_clip)

        z0 = float(rng.uniform(35, 55))
        n_pts = len(spans) + 1
        lateral_offsets = _smooth_meander_offsets(
            rng, n_pts,
            # amp_range=(30.0, 85.0),
            amp_range=(230.0, 285.0),
            local_jitter=5.0,
        )

        positions = [[x0 + float(lateral_offsets[0]), y0, z0]]
        y, z = y0, z0
        for i, span in enumerate(spans, start=1):
            y = y + float(span)
            x = x0 + float(lateral_offsets[i])
            z = z + float(rng.uniform(-1.2, 1.2))
            positions.append([x, y, z])

    positions = np.array(positions, dtype=np.float32)
    positions[:, 0] = np.clip(positions[:, 0], 50, Lx - 50)
    positions[:, 1] = np.clip(positions[:, 1], 50, Ly - 50)
    positions[:, 2] = np.clip(positions[:, 2], 25, 75)

    return positions, np.array(spans, dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# 主场景生成函数
# ══════════════════════════════════════════════════════════════════════════════

def generate_scenario(
    config: dict,
    rng: np.random.Generator = None
) -> Dict:
    """
    生成 220kV 单回训练场景。

    返回字段
    --------
    tasks_info       : ndarray [N,11]  (entry_xyz, exit_xyz, srv, tw_e, tw_l, line_id, priority)
    stations_info    : ndarray [M,4]   (x, y, z, capacity)
    uav_init_pos     : ndarray [K,3]
    uav_init_battery : ndarray [K]
    power_lines      : List[ndarray]  物理电网折线（可视化用）
    spans_per_line   : List[ndarray]  每条线路的档距长度（可视化用）
    graph_nodes      : ndarray [V,3]
    graph_edges      : List[Tuple]    (src, dst, edge_type)
    task_node_ids    : ndarray [N,2]
    task_graph_nodes : ndarray [N,2]   任务入口/出口对应的图节点索引
    station_node_ids : ndarray [M]
    active_task_edges: set             有任务覆盖的巡检边集合
    """
    if rng is None:
        rng = np.random.default_rng()

    N  = config['NUM_TASKS']
    M  = config['NUM_STATIONS']
    K  = config['NUM_UAVS']
    Lx, Ly, _ = config['MAP_SIZE']

    # ── 220kV 空间参数 ──────────────────────────────────────────────────
    GX            = config.get('CORRIDOR_TRANSIT_GRID_X',   6)
    GY            = config.get('CORRIDOR_TRANSIT_GRID_Y',   6)
    Z_L0          = config.get('CORRIDOR_Z_LOWER_GRID',     25.0)
    Z_L1          = config.get('CORRIDOR_Z_TRANSIT_L1',    100.0)
    Z_ABOVE       = config.get('CORRIDOR_Z_INSPECT_ABOVE',   8.0)
    SIDE_OFFSET   = config.get('CORRIDOR_SIDE_OFFSET',       18.0)
    LINE_LENGTHS  = config.get('LINE_LENGTH_RANGE',          (3000, 8000))
    SPAN_MEAN     = config.get('SPAN_MEAN',                  330.0)
    SPAN_STD      = config.get('SPAN_STD',                   40.0)
    SPAN_CLIP     = config.get('SPAN_CLIP',                  (260, 420))
    PORTAL_EVERY  = config.get('PORTAL_EVERY_N_SPANS',        2)
    EDGE_SPLIT    = config.get('EDGE_SPLIT_LEN',             90.0)
    point_ratio   = config.get('POINT_TASK_RATIO',           0.4)
    N_line        = N - int(N * point_ratio)
    corridor_side_mode = str(config.get('CORRIDOR_SIDE_MODE', 'dual')).lower()
    cross_link_mode = str(config.get('CROSS_LINK_MODE', 'terminal')).lower()
    cross_link_every = max(1, int(config.get('CROSS_LINK_EVERY_N_SPANS', 2)))
    station_layout = str(config.get('STATION_LAYOUT', 'portal_anchored')).lower()
    task_side_demand_mode = str(
        config.get('TASK_SIDE_DEMAND_MODE', 'supply_coupled')
    ).lower()
    dual_required_demand = task_side_demand_mode in {
        'dual_required',
        'both_sides_required',
        'fixed_dual',
    }
    task_attach_mode = str(config.get('TASK_ATTACH_MODE', 'l1_shortcut')).lower()
    corridor_bound_tasks = task_attach_mode in {
        'corridor_bound',
        'bound_to_corridor',
        'corridor',
    }
    ramp_access_mode = str(config.get('CORRIDOR_RAMP_ACCESS_MODE', 'all')).lower()
    portal_only_ramps = ramp_access_mode in {'portal_only', 'portal', 'portals'}

    # ── 图结构 ────────────────────────────────────────────────────────────
    nodes: List[np.ndarray] = []
    edges: List[Tuple]      = []

    def add_node(pos) -> int:
        nodes.append(np.array(pos, dtype=np.float32))
        return len(nodes) - 1

    def nearest_in(pos: np.ndarray, idx_list: List[int]) -> int:
        """返回 idx_list 中距离 pos 最近的节点索引（仅用 XY 平面距离）。"""
        p2 = pos[:2]
        return min(idx_list,
                   key=lambda ni: float(np.linalg.norm(p2 - nodes[ni][:2])))

    def perp_offset_2d(a: np.ndarray, b: np.ndarray, dist: float) -> np.ndarray:
        """线段 a→b 的左法线方向，乘以 dist。dist>0=左，dist<0=右。"""
        d = b[:2] - a[:2]
        ln = np.linalg.norm(d)
        if ln < 1e-6:
            return np.array([dist, 0.0, 0.0], dtype=np.float32)
        perp = np.array([-d[1], d[0]], dtype=np.float32) / ln
        return np.array([perp[0]*dist, perp[1]*dist, 0.0], dtype=np.float32)

    # ══════════════════════════════════════════════════════════════════════════
    # 1. L0 / L1 高速干线网格
    # ══════════════════════════════════════════════════════════════════════════
    gx = np.linspace(Lx * 0.05, Lx * 0.95, GX)
    gy = np.linspace(Ly * 0.05, Ly * 0.95, GY)

    tL0 = np.empty((GX, GY), dtype=int)
    tL1 = np.empty((GX, GY), dtype=int)
    all_L0: List[int] = []
    all_L1: List[int] = []

    for i, x in enumerate(gx):
        for j, y in enumerate(gy):
            n0 = add_node([x, y, Z_L0])
            n1 = add_node([x, y, Z_L1])
            tL0[i, j] = n0
            tL1[i, j] = n1
            all_L0.append(n0)
            all_L1.append(n1)
            edges.append((n0, n1, 'lo_vertical'))   # L0 ↔ L1 垂直贯通

    for i in range(GX):
        for j in range(GY):
            if i + 1 < GX:
                edges.append((tL0[i,j], tL0[i+1,j], 'transit_L0'))
                edges.append((tL1[i,j], tL1[i+1,j], 'transit_L1'))
            if j + 1 < GY:
                edges.append((tL0[i,j], tL0[i,j+1], 'transit_L0'))
                edges.append((tL1[i,j], tL1[i,j+1], 'transit_L1'))

    # ══════════════════════════════════════════════════════════════════════════
    # 2. 按档距生成 220kV 线路 + 左右巡检走廊 + 确定性 portal
    # ══════════════════════════════════════════════════════════════════════════
    num_lines = int(config.get('NUM_POWER_LINES', 2))
    # Optional explicit tower geometry for custom corridor profiles.
    explicit_lines = config.get('LINE_TOWER_POSITIONS')
    if explicit_lines is not None and len(explicit_lines) != num_lines:
        raise ValueError('LINE_TOWER_POSITIONS must contain NUM_POWER_LINES lines')

    power_lines: List[np.ndarray] = []
    spans_per_line: List[np.ndarray] = []
    insp_edges: List[Tuple[int, int, str, int]] = []
    all_insp: List[int] = []
    line_insp_edges: List[List[Tuple[int, int, str, int]]] = []
    line_demand_edges_by_side: List[Dict[str, List[Tuple[int, int, int]]]] = []
    # 记录每条线路的 portal 节点索引（用于可视化）
    portal_nodes_per_line: List[List[int]] = []

    for line_idx in range(num_lines):
        # ── 按槽位生成水平/垂直直线 ─────────────────────────────────────────
        if explicit_lines is None:
            phys, spans = generate_tower_positions(
                rng, Lx, Ly,
                line_length_range=LINE_LENGTHS,
                span_mean=SPAN_MEAN, span_std=SPAN_STD, span_clip=SPAN_CLIP,
                line_idx=line_idx, num_lines=num_lines,
            )
        else:
            phys = np.asarray(explicit_lines[line_idx], dtype=np.float32)
            if phys.ndim != 2 or phys.shape[1] != 3 or len(phys) < 2 or not np.isfinite(phys).all():
                raise ValueError('Each explicit line requires at least two finite XYZ tower positions')
            if (phys[:, 0].min() < 50 or phys[:, 0].max() > Lx - 50
                    or phys[:, 1].min() < 50 or phys[:, 1].max() > Ly - 50
                    or phys[:, 2].min() < 0 or phys[:, 2].max() > config['MAP_SIZE'][2]):
                raise ValueError('Explicit tower geometry is outside the configured map')
            spans = np.linalg.norm(np.diff(phys[:, :2], axis=0), axis=1)
            if np.any(spans <= 1e-6):
                raise ValueError('Consecutive explicit towers must have distinct horizontal positions')
        power_lines.append(phys)
        spans_per_line.append(spans)
        n_towers = len(phys)
        this_line_edges: List[Tuple[int, int, str, int]] = []
        this_portals: List[int] = []

        # ── 构建单侧巡检走廊（确定性 portal）───────────────────────────────
        def build_side_corridor(
            side_sign: float,
            edge_type: str,
            expose_to_graph: bool = True,
        ) -> Tuple[List[int], List[int], List[Tuple[int, int, int]]]:
            """
            沿塔位序列某侧生成巡检走廊节点链。
            expose_to_graph=False 时只生成物理需求节点，不开放该侧通道边。
            """
            corridor: List[int] = []
            portals_at_tower: List[int] = []
            side_demand_edges: List[Tuple[int, int, int]] = []

            for k, pt in enumerate(phys):
                if k < len(phys) - 1:
                    perp = perp_offset_2d(phys[k], phys[k+1], side_sign * SIDE_OFFSET)
                else:
                    perp = perp_offset_2d(phys[k-1], phys[k], side_sign * SIDE_OFFSET)

                base = pt + np.array([perp[0], perp[1], Z_ABOVE], dtype=np.float32)
                cn = add_node(base)
                corridor.append(cn)
                all_insp.append(cn)

                # ── 确定性 portal 生成 ───────────────────────────────────
                is_end_tower = (k == 0 or k == len(phys) - 1)
                needs_ramp_down = (k % PORTAL_EVERY == 0) or is_end_tower

                ramp_is_open = expose_to_graph and (
                    (not portal_only_ramps) or needs_ramp_down
                )
                if ramp_is_open:
                    edges.append((cn, nearest_in(nodes[cn], all_L1), 'ramp_up'))

                if needs_ramp_down:
                    if expose_to_graph:
                        edges.append((cn, nearest_in(nodes[cn], all_L0), 'ramp_down'))
                    portals_at_tower.append(cn)

            # 走廊内部串联（EDGE_SPLIT_LEN 边细分，为CBS做准备）
            k = 0
            while k < len(corridor) - 1:
                src, dst = corridor[k], corridor[k + 1]
                p_a = nodes[src]
                p_b = nodes[dst]
                seg_len = float(np.linalg.norm(p_b - p_a))

                if seg_len > EDGE_SPLIT * 1.5:
                    # 长边细分：每段约 EDGE_SPLIT 米
                    n_segs = max(2, int(np.ceil(seg_len / EDGE_SPLIT)))
                    last = src
                    for s in range(1, n_segs + 1):
                        if s == n_segs:
                            sub_n = dst
                        else:
                            frac = s / n_segs
                            sub_pos = p_a + (p_b - p_a) * frac
                            sub_n = add_node(sub_pos)
                        side_demand_edges.append((last, sub_n, k))
                        if expose_to_graph:
                            edges.append((last, sub_n, edge_type))
                            insp_edges.append((last, sub_n, edge_type, k))
                            this_line_edges.append((last, sub_n, edge_type, k))
                        last = sub_n
                    k += 1
                else:
                    side_demand_edges.append((src, dst, k))
                    if expose_to_graph:
                        edges.append((src, dst, edge_type))
                        insp_edges.append((src, dst, edge_type, k))
                        this_line_edges.append((src, dst, edge_type, k))
                    k += 1

            return corridor, portals_at_tower, side_demand_edges

        left_corr, left_portals, left_demand_edges = build_side_corridor(
            +1.0, 'insp_left', expose_to_graph=True
        )
        open_right = corridor_side_mode not in {'single', 'single_left', 'left_only'}
        build_right_physical = open_right or dual_required_demand
        if build_right_physical:
            right_corr, right_portals, right_demand_edges = build_side_corridor(
                -1.0, 'insp_right', expose_to_graph=open_right
            )
        else:
            right_corr, right_portals, right_demand_edges = [], [], []
        line_insp_edges.append(this_line_edges)
        line_demand_edges_by_side.append({
            'left': left_demand_edges,
            'right': right_demand_edges,
        })
        if dual_required_demand:
            portal_nodes_per_line.append(left_portals + right_portals)
        else:
            portal_nodes_per_line.append(left_portals + (right_portals if open_right else []))

        # 左右走廊互通（换侧节点）。默认保持原 terminal 行为，主文实验可切到 periodic。
        if left_corr and right_corr and open_right:
            if cross_link_mode == 'terminal':
                edges.append((left_corr[0], right_corr[0], 'cross_link'))
                edges.append((left_corr[-1], right_corr[-1], 'cross_link'))
            elif cross_link_mode == 'periodic':
                for k in range(min(len(left_corr), len(right_corr))):
                    is_end_tower = k == 0 or k == min(len(left_corr), len(right_corr)) - 1
                    if is_end_tower or k % cross_link_every == 0:
                        edges.append((left_corr[k], right_corr[k], 'cross_link'))
            elif cross_link_mode in {'none', 'off', 'false'}:
                pass
            else:
                raise ValueError(f'Unknown CROSS_LINK_MODE: {cross_link_mode}')

    # ══════════════════════════════════════════════════════════════════════════
    # 3. 基站选址（portal锚点 + 最远点采样，替代随机L0）
    # ══════════════════════════════════════════════════════════════════════════
    # ── 3a. 数量：直接使用 config 中固定的 NUM_STATIONS ───────────────────────
    M = int(config.get('NUM_STATIONS', 4))

    # ── 3b. 候选锚点：所有 portal 投影到最近 L0 ──────────────────────────────
    candidate_anchor_nodes: List[int] = []
    l0_xy = np.array([nodes[ni][:2] for ni in all_L0], dtype=np.float32)
    for line_portals in portal_nodes_per_line:
        for pn in line_portals:
            p_pos = nodes[pn]
            dists = np.linalg.norm(l0_xy - p_pos[:2], axis=1)
            nearest_l0 = all_L0[int(np.argmin(dists))]
            if nearest_l0 not in candidate_anchor_nodes:
                candidate_anchor_nodes.append(nearest_l0)
    if len(candidate_anchor_nodes) < M:
        candidate_anchor_nodes = list(all_L0)

    def select_farthest_anchors(pool: List[int]) -> List[int]:
        """从候选 L0 节点中做最远点采样，返回 M 个锚点。"""
        if not pool:
            pool = list(all_L0)
        cand_xy = np.array([nodes[ni][:2] for ni in pool], dtype=np.float32)
        selected: List[int] = []

        centroid = cand_xy.mean(axis=0)
        first_idx = int(np.argmin(np.linalg.norm(cand_xy - centroid, axis=1)))
        selected.append(pool[first_idx])

        d_min_station = min(Lx, Ly) * 0.25
        while len(selected) < M:
            best_dist, best_anchor = -1.0, None
            for anchor in pool:
                if anchor in selected:
                    continue
                anchor_pos = nodes[anchor][:2]
                min_d = min(float(np.linalg.norm(anchor_pos - nodes[a][:2]))
                            for a in selected)
                if min_d >= d_min_station and min_d > best_dist:
                    best_dist = min_d
                    best_anchor = anchor
            if best_anchor is None:
                remaining = [a for a in pool if a not in selected]
                if not remaining:
                    remaining = list(pool)
                best_anchor = max(
                    remaining,
                    key=lambda a: min(float(np.linalg.norm(nodes[a][:2] - nodes[sa][:2]))
                                      for sa in selected),
                )
            selected.append(best_anchor)
        return selected

    if station_layout == 'portal_anchored':
        selected_anchors = select_farthest_anchors(candidate_anchor_nodes)
    elif station_layout == 'random_l0':
        if len(all_L0) >= M:
            idx = rng.choice(len(all_L0), size=M, replace=False)
            selected_anchors = [all_L0[int(i)] for i in idx]
        else:
            selected_anchors = [all_L0[int(i % len(all_L0))] for i in range(M)]
    elif station_layout == 'centralized':
        center = np.array([Lx * 0.5, Ly * 0.5], dtype=np.float32)
        selected_anchors = sorted(
            all_L0,
            key=lambda ni: float(np.linalg.norm(nodes[ni][:2] - center)),
        )[:M]
    elif station_layout in {'uniform_spread', 'uniform'}:
        selected_anchors = select_farthest_anchors(list(all_L0))
    else:
        raise ValueError(f'Unknown STATION_LAYOUT: {station_layout}')

    sta_xy = np.array([nodes[a][:2] for a in selected_anchors], dtype=np.float32)
    if 'FIXED_STATION_HEIGHT' in config:
        station_height = float(config['FIXED_STATION_HEIGHT'])
        if not np.isfinite(station_height) or not 0 <= station_height <= Z_L0:
            raise ValueError('FIXED_STATION_HEIGHT must be finite and between ground and L0')
        sta_z = np.full((M, 1), station_height)
    else:
        sta_z = rng.uniform(0, 15, (M, 1))
    default_cap = max(1, int(np.ceil(K / max(M, 1) / 2)))
    if 'STATION_CAPACITIES' in config:
        cap_list = list(config['STATION_CAPACITIES'])[:M]
        while len(cap_list) < M:
            cap_list.append(default_cap)
        sta_cap = np.array(cap_list, dtype=np.float32).reshape(M, 1)
    else:
        sta_cap = np.full((M, 1), config.get('STATION_CAPACITY', default_cap),
                          dtype=np.float32)

    stations_info = np.hstack([
        sta_xy[:, :1], sta_xy[:, 1:], sta_z, sta_cap
    ]).astype(np.float32)

    station_node_ids = np.zeros(M, dtype=np.int32)
    for m, s_pos in enumerate(stations_info):
        sn = add_node(s_pos[:3])
        l0_anchor = selected_anchors[m]
        edges.append((sn, l0_anchor, 'terminal_channel'))
        station_node_ids[m] = sn

    # ══════════════════════════════════════════════════════════════════════════
    # 4. 任务生成（塔位任务 + 档距任务）
    # ══════════════════════════════════════════════════════════════════════════
    V_INSPECT = config.get('V_INSPECT_SPEED', 5.0)
    V_TRANSIT = config.get('V_TRANSIT_SPEED', 15.0)
    PT_SRV_TIME = config.get('POINT_SERVICE_TIME', 30.0)
    MAX_FLIGHT_TIME = config.get('MAX_FLIGHT_TIME', 2400.0)

    tasks_entry   = np.zeros((N, 3), dtype=np.float32)
    tasks_exit    = np.zeros((N, 3), dtype=np.float32)
    task_node_ids = np.zeros((N, 2), dtype=np.int32)
    task_service_node_ids = np.zeros((N, 2), dtype=np.int32)
    service_times = np.zeros(N, dtype=np.float32)
    task_line_ids = np.full(N, -1, dtype=np.int32)
    task_priority = np.ones(N, dtype=np.float32)
    task_required_side = np.full(N, -1, dtype=np.int8)
    task_required_edge_type = np.empty(N, dtype=object)
    task_required_edge_type[:] = ''
    task_span_ids = np.full(N, -1, dtype=np.int32)
    task_is_side_constrained = np.zeros(N, dtype=np.int8)

    balance_mode = config.get('TASK_BALANCE_MODE', 'uniform')
    priority_dist = config.get('TASK_PRIORITY_DIST', None)

    def _side_code(edge_type: str) -> int:
        if edge_type == 'insp_left':
            return 0
        if edge_type == 'insp_right':
            return 1
        return -1

    def pick_edge_for_task(task_idx: int) -> Tuple[int, int, int, str, int, int]:
        """均衡选取巡检边，返回 (src, dst, line_idx, edge_type, span_id, side_code)。"""
        if dual_required_demand:
            lidx = task_idx % num_lines if balance_mode == 'uniform' else int(rng.integers(0, num_lines))
            side_label = 'left' if task_idx % 2 == 0 else 'right'
            pool = line_demand_edges_by_side[lidx].get(side_label, [])
            if not pool:
                side_label = 'right' if side_label == 'left' else 'left'
                pool = line_demand_edges_by_side[lidx].get(side_label, [])
            if not pool:
                raise ValueError('dual_required task demand requested, but no physical side-demand edges exist')
            src, dst, span_id = pool[int(rng.integers(0, len(pool)))]
            edge_type = 'insp_left' if side_label == 'left' else 'insp_right'
            return src, dst, lidx, edge_type, int(span_id), _side_code(edge_type)

        if balance_mode == 'uniform' and len(line_insp_edges) > 0:
            lidx = task_idx % num_lines
            pool = line_insp_edges[lidx]
            if pool:
                src, dst, edge_type, span_id = pool[int(rng.integers(0, len(pool)))]
                return src, dst, lidx, edge_type, int(span_id), _side_code(edge_type)
        if not insp_edges:
            raise ValueError('No open inspection edges are available for task generation')
        src, dst, edge_type, span_id = insp_edges[int(rng.integers(0, len(insp_edges)))]
        return src, dst, -1, edge_type, int(span_id), _side_code(edge_type)

    active_task_edges: set = set()

    for i in range(N):
        src, dst, lidx, edge_type, span_id, side_code = pick_edge_for_task(i)
        p_s, p_e = nodes[src], nodes[dst]
        task_line_ids[i] = lidx
        task_required_side[i] = side_code
        task_required_edge_type[i] = edge_type
        task_span_ids[i] = span_id
        task_is_side_constrained[i] = 1 if dual_required_demand else 0

        if i < N_line:
            # 档距任务：沿走廊边飞行
            tasks_entry[i] = p_s
            tasks_exit[i]  = p_e
            task_service_node_ids[i, 0] = src
            task_service_node_ids[i, 1] = dst
            dist = float(np.linalg.norm(p_e - p_s))
            service_times[i] = dist / V_INSPECT
        else:
            # 塔位任务：悬停点检
            pt_node = src if rng.random() < 0.5 else dst
            pt = nodes[pt_node]
            tasks_entry[i]  = pt
            tasks_exit[i]   = pt
            task_service_node_ids[i, 0] = pt_node
            task_service_node_ids[i, 1] = pt_node
            service_times[i] = PT_SRV_TIME

        task_node_ids[i, 0] = src
        task_node_ids[i, 1] = dst
        active_task_edges.add((src, dst))

    # 优先级赋值：塔位任务 priority=1.5，档距任务 priority=1.0
    for i in range(N):
        is_point = float(np.linalg.norm(tasks_exit[i] - tasks_entry[i])) < 1.0
        default_p = 1.5 if is_point else 1.0
        if priority_dist is not None:
            task_priority[i] = float(priority_dist.get(default_p, default_p))
        else:
            task_priority[i] = default_p

    # 时间窗：由物理飞航时间推算（而非随机撒点）
    #   tw_earliest = 最近基站/portal 到任务入口的飞行时间 + 安全缓冲
    #   tw_latest  = tw_earliest + 服务时间 + 剩余续航余量
    tw_earliest = np.zeros((N, 1), dtype=np.float32)
    tw_latest   = np.zeros((N, 1), dtype=np.float32)

    # 时间窗：由最近真实基站的飞行时间推算（而非全L0网格）
    station_xy = stations_info[:, :2]

    for i in range(N):
        entry_xyz = tasks_entry[i]
        dists_sta = np.linalg.norm(station_xy - entry_xyz[:2], axis=1)
        fly_in_time = float(dists_sta.min()) / V_TRANSIT
        tw_earliest[i, 0] = fly_in_time + 30.0   # 30s 安全缓冲

        # 最晚 = 最早 + 服务时间 + 1/3 续航余量
        slack = MAX_FLIGHT_TIME / 3.0
        tw_latest[i, 0] = min(tw_earliest[i, 0] + service_times[i] + slack, MAX_FLIGHT_TIME)

    tasks_info = np.concatenate(
        [tasks_entry, tasks_exit,
         service_times.reshape(N, 1),
         tw_earliest, tw_latest,
         task_line_ids.reshape(N, 1).astype(np.float32),
         task_priority.reshape(N, 1)],
        axis=1
    ).astype(np.float32)

    # ══════════════════════════════════════════════════════════════════════════
    # 4b. 确定性任务接入
    # ══════════════════════════════════════════════════════════════════════════
    def connect_task_point_to_grids(pos: np.ndarray) -> int:
        """
        将任务坐标点确定性接入 L1 路网。
        每个任务点必定有至少 1 条 task_connect_up（连 L1）。
        """
        tn = add_node(pos)

        l1_near = sorted(all_L1,
                         key=lambda ni: float(np.linalg.norm(pos - nodes[ni])))[:2]
        edges.append((tn, l1_near[0], 'task_connect_up'))
        if len(l1_near) > 1:
            edges.append((tn, l1_near[1], 'task_connect_up'))

        return tn

    task_graph_nodes = np.zeros((N, 2), dtype=np.int32)
    if corridor_bound_tasks:
        task_graph_nodes[:, :] = task_service_node_ids
    else:
        for i in range(N):
            task_graph_nodes[i, 0] = connect_task_point_to_grids(tasks_entry[i])
            if float(np.linalg.norm(tasks_entry[i] - tasks_exit[i])) > 1.0:
                task_graph_nodes[i, 1] = connect_task_point_to_grids(tasks_exit[i])
            else:
                task_graph_nodes[i, 1] = task_graph_nodes[i, 0]

    # ══════════════════════════════════════════════════════════════════════════
    # 5. 无人机初始状态
    # ══════════════════════════════════════════════════════════════════════════
    uav_init_pos = np.array(
        [stations_info[k % M, :3] for k in range(K)], dtype=np.float32
    )
    uav_init_battery = np.full(K, config['MAX_BATTERY'], dtype=np.float32)

    return {
        'tasks_info':        tasks_info,
        'stations_info':     stations_info,
        'uav_init_pos':      uav_init_pos,
        'uav_init_battery':  uav_init_battery,
        'power_lines':       power_lines,
        'spans_per_line':    spans_per_line,
        'graph_nodes':       np.array(nodes, dtype=np.float32),
        'graph_edges':       edges,
        'task_node_ids':     task_node_ids,
        'task_graph_nodes':  task_graph_nodes,
        'station_node_ids':  station_node_ids,
        'active_task_edges': active_task_edges,
        'task_required_side': task_required_side,
        'task_required_edge_type': task_required_edge_type,
        'task_line_ids': task_line_ids,
        'task_span_ids': task_span_ids,
        'task_is_side_constrained': task_is_side_constrained,
        'task_side_demand_mode': task_side_demand_mode,
        'task_attach_mode': task_attach_mode,
        'corridor_ramp_access_mode': ramp_access_mode,
        'portal_nodes':      portal_nodes_per_line,  # 可视化用
    }


# =============================================================================
# 可视化入口（直接运行 python env/scenario.py 时执行）
# =============================================================================
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--scale', default='small',
                        choices=['small', 'medium', 'large', 'xlarge'])
    args = parser.parse_args()

    import matplotlib
    try:
        matplotlib.use('TkAgg')
    except Exception:
        try:
            matplotlib.use('Qt5Agg')
        except Exception:
            matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    from configs.scale_configs import get_scale_config
    from env.micro_planner import MicroPlanner

    cfg, _ = get_scale_config(args.scale)
    rng = np.random.default_rng(cfg.get('SEED', 42))

    sc = generate_scenario(cfg, rng)
    planner = MicroPlanner(sc, cfg)
    G = planner.G

    tasks = sc['tasks_info']
    span_dist = np.linalg.norm(tasks[:, 0:3] - tasks[:, 3:6], axis=1)
    is_pt = span_dist < 1.0
    n_pt  = int(is_pt.sum())

    print(f'  220kV Line(s) : {len(sc["power_lines"])}')
    print(f'  Span stats     : mean={sc["spans_per_line"][0].mean():.0f}m, '
          f'std={sc["spans_per_line"][0].std():.0f}m')
    print(f'  Tasks          : {len(tasks)}  (tower={n_pt}, span={len(tasks)-n_pt})')
    print(f'  Nodes          : {G.number_of_nodes()}')
    print(f'  Edges          : {G.number_of_edges()}')
    print(f'  Stations        : {len(sc["station_node_ids"])}')
    print(f'  Portals        : {sum(len(p) for p in sc["portal_nodes"])}')
    print()

    out_dir = os.path.join(_PROJECT, 'output')
    os.makedirs(out_dir, exist_ok=True)

    color_map = {
        'transit_L0':          '#a8c8ff',
        'transit_L1':          '#ffb8b8',
        'lo_vertical':         '#cccccc',
        'ramp_up':            '#44cc44',
        'ramp_down':          '#44aaff',
        'task_connect_up':     '#bbbbbb',
        'task_connect_down':  '#bbbbbb',
        'insp_left':          '#ff6666',
        'insp_right':         '#ff6666',
        'cross_link':         '#dddddd',
        'terminal_channel':   '#ffdd44',
    }

    fig = plt.figure(figsize=(20, 8))
    fig.suptitle(
        f'220kV Single-Circuit Training Scenario  —  '
        f'N={cfg["NUM_TASKS"]}  M={cfg["NUM_STATIONS"]}  K={cfg["NUM_UAVS"]}',
        fontsize=14, fontweight='bold'
    )

    # ── 左图：3D ─────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(121, projection='3d')
    for u, v, d in G.edges(data=True):
        pu, pv = G.nodes[u]['pos'], G.nodes[v]['pos']
        c = color_map.get(d.get('edge_type', ''), '#888888')
        et = d.get('edge_type', '')
        if 'ramp' in et:
            ax1.plot([pu[0], pv[0]], [pu[1], pv[1]], [pu[2], pv[2]],
                    color=c, lw=0.6, linestyle='dashed', alpha=0.7)
        elif 'insp' in et:
            ax1.plot([pu[0], pv[0]], [pu[1], pv[1]], [pu[2], pv[2]],
                    color=c, lw=2.0, alpha=0.7)
        elif et in ('transit_L0', 'transit_L1'):
            ax1.plot([pu[0], pv[0]], [pu[1], pv[1]], [pu[2], pv[2]],
                    color=c, lw=0.4, alpha=0.3)
        else:
            ax1.plot([pu[0], pv[0]], [pu[1], pv[1]], [pu[2], pv[2]],
                    color=c, lw=0.3, alpha=0.35)

    # 绘制电网折线
    for line_pts in sc['power_lines']:
        pts = np.array(line_pts)
        ax1.plot(pts[:, 0], pts[:, 1], pts[:, 2], 'k-', lw=2.0, alpha=0.6)
        # 塔位标注（已注释倒三角和地面竖线）
        for t_idx, p in enumerate(pts):
            # ax1.scatter(*p, color='black', s=15, marker='v', zorder=5)  # 黑色倒三角
            # ax1.plot([p[0], p[0]], [p[1], p[1]], [0.0, p[2]],             # 塔杆地面竖线
            #          color='dimgray', lw=1.0, alpha=0.7, zorder=4)
            show_label = (t_idx == 0 or t_idx == len(pts) - 1 or t_idx % 5 == 0)
            if show_label:
                ax1.text(p[0], p[1], p[2] + 5, f'T{t_idx}', fontsize=6, color='black')

    # portal 节点高亮
    for line_portals in sc['portal_nodes']:
        for pn in line_portals:
            p = G.nodes[pn]['pos']
            ax1.scatter(*p, color='lime', s=40, marker='*', zorder=12, edgecolors='darkgreen', linewidths=0.8)

    # 基站
    for m, nid in enumerate(sc['station_node_ids']):
        p = G.nodes[int(nid)]['pos']
        ax1.scatter(*p, color='gold', s=200, marker='^', zorder=10, edgecolors='black')
        ax1.text(p[0], p[1], p[2] + 8, f'S{m}', fontsize=9, color='darkgoldenrod', fontweight='bold')

    # 无人机初始位置
    for k, pos in enumerate(sc['uav_init_pos']):
        ax1.scatter(*pos, color='royalblue', s=100, marker='o', zorder=11, edgecolors='white', linewidths=1)
        ax1.text(pos[0], pos[1], pos[2] + 8, f'U{k}', fontsize=9, color='navy', fontweight='bold')

    # 任务
    for i in range(len(tasks)):
        entry, exit_ = tasks[i, 0:3], tasks[i, 3:6]
        c = '#22cc44' if is_pt[i] else '#cc4422'
        ax1.scatter(*entry, color=c, s=40, marker='.')
        ax1.scatter(*exit_,  color=c, s=40, marker='x')
        ax1.plot([entry[0], exit_[0]], [entry[1], exit_[1]], [entry[2], exit_[2]], color=c, lw=1.2, alpha=0.7)

    from matplotlib.lines import Line2D
    ax1.legend(handles=[
        Line2D([0],[0], color='#a8c8ff', lw=1.5, label='transit_L0'),
        Line2D([0],[0], color='#ffb8b8', lw=1.5, label='transit_L1'),
        Line2D([0],[0], color='#ff6666', lw=2.0, label='insp corridor'),
        Line2D([0],[0], color='#44cc44', lw=0.6, linestyle='dashed', label='ramp_up'),
        Line2D([0],[0], color='#44aaff', lw=0.6, linestyle='dashed', label='ramp_down'),
        Line2D([0],[0], color='k',        lw=2.0, label='power line'),
        Line2D([0],[0], marker='*', color='lime',  markersize=12, linestyle='None', label='portal'),
        Line2D([0],[0], marker='^', color='gold',  markersize=10, linestyle='None', label='Station'),
        Line2D([0],[0], marker='o', color='royalblue', markersize=8, linestyle='None', label='UAV start'),
        Line2D([0],[0], marker='.', color='#22cc44',  markersize=8, linestyle='None', label='Tower task'),
        Line2D([0],[0], marker='.', color='#cc4422',  markersize=8, linestyle='None', label='Span task'),
    ], loc='upper left', fontsize=8, ncol=2, framealpha=0.85,
       bbox_to_anchor=(1.04, 1), borderaxespad=0)
    ax1.set_xlabel('X (m)', fontsize=10); ax1.set_ylabel('Y (m)', fontsize=10)
    ax1.set_zlabel('Z (m)', fontsize=10)
    # ════════════════════════════════════════════════════════════════════
    # 【修改此处】调整 3D 图的可视化范围（单位：米）
    # ════════════════════════════════════════════════════════════════════
    ax1.set_xlim(0, 8000)     # ← 取消注释并修改 x 范围
    # ax1.set_ylim(0, Ly)     # ← 取消注释并修改 y 范围
    # ax1.set_zlim(0, 150)    # ← 取消注释并修改 z 范围（建议不超过 150m）
    # ════════════════════════════════════════════════════════════════════
    ax1.set_title('3D Corridor Network', fontsize=12, fontweight='bold')

    # ── 右图：XY 投影 ──────────────────────────────────────────────────────
    ax2 = fig.add_subplot(122)
    Lx, Ly, _ = cfg['MAP_SIZE']
    # ════════════════════════════════════════════════════════════════════
    # 【修改此处】调整 XY 投影的可视化范围（单位：米）
    # ════════════════════════════════════════════════════════════════════
    xlim = (0, Lx)   # ← 修改 x 范围，如：(0, 5000)
    ylim = (0, Ly)   # ← 修改 y 范围，如：(0, 4000)
    # ════════════════════════════════════════════════════════════════════

    for u, v, d in G.edges(data=True):
        pu, pv = G.nodes[u]['pos'], G.nodes[v]['pos']
        c = color_map.get(d.get('edge_type', ''), '#888888')
        et = d.get('edge_type', '')
        if 'ramp' in et:
            ax2.plot([pu[0], pv[0]], [pu[1], pv[1]], color=c, lw=0.5, linestyle='dashed', alpha=0.7)
        elif 'insp' in et:
            ax2.plot([pu[0], pv[0]], [pu[1], pv[1]], color=c, lw=1.8, alpha=0.7)
        elif et in ('transit_L0', 'transit_L1'):
            ax2.plot([pu[0], pv[0]], [pu[1], pv[1]], color=c, lw=0.3, alpha=0.3)
        else:
            ax2.plot([pu[0], pv[0]], [pu[1], pv[1]], color=c, lw=0.3, alpha=0.35)

    # 电网折线
    for line_idx, line_pts in enumerate(sc['power_lines']):
        pts = np.array(line_pts)
        ax2.plot(pts[:, 0], pts[:, 1], 'k-', lw=2.0, alpha=0.6)
        # 档距标注（每4档显示一次）
        for s_idx in range(len(pts) - 1):
            if s_idx % 4 == 0 and s_idx < len(sc['spans_per_line'][line_idx]):
                mid = (pts[s_idx, :2] + pts[s_idx + 1, :2]) / 2
                span_val = sc['spans_per_line'][line_idx][s_idx]
                ax2.text(mid[0], mid[1], f'{span_val:.0f}m',
                         fontsize=5, color='gray', ha='center', va='bottom', alpha=0.8)
        # 塔位标注（已注释倒三角）
        for t_idx, p in enumerate(pts):
            # ax2.scatter(p[0], p[1], color='black', s=15, marker='v', zorder=5)  # 黑色倒三角
            show_label = (t_idx == 0 or t_idx == len(pts) - 1 or t_idx % 5 == 0)
            if show_label:
                ax2.text(p[0] + 20, p[1] + 20, f'T{t_idx}', fontsize=7, color='black')

    # portal 节点
    for line_portals in sc['portal_nodes']:
        for pn in line_portals:
            p = G.nodes[pn]['pos']
            ax2.scatter(p[0], p[1], color='lime', s=40, marker='*', zorder=12, edgecolors='darkgreen', linewidths=0.5)

    # 基站
    for m, nid in enumerate(sc['station_node_ids']):
        p = G.nodes[int(nid)]['pos']
        ax2.scatter(p[0], p[1], color='gold', s=200, marker='^', zorder=10, edgecolors='black')
        ax2.text(p[0] + 30, p[1] + 30, f'S{m}', fontsize=10, color='darkgoldenrod', fontweight='bold')

    # 无人机
    for k, pos in enumerate(sc['uav_init_pos']):
        ax2.scatter(pos[0], pos[1], color='royalblue', s=100, marker='o', zorder=10, edgecolors='white', linewidths=1)
        ax2.text(pos[0] + 30, pos[1] + 30, f'U{k}', fontsize=10, color='navy', fontweight='bold')

    # 任务
    for i in range(len(tasks)):
        entry, exit_ = tasks[i, 0:3], tasks[i, 3:6]
        c = '#22cc44' if is_pt[i] else '#cc4422'
        ax2.plot([entry[0], exit_[0]], [entry[1], exit_[1]], color=c, lw=2.0, alpha=0.8)

    # 右图图例（放在外部右侧）
    ax2_legend = ax2.legend(handles=[
        Line2D([0],[0], color='#a8c8ff', lw=1.5, label='transit_L0'),
        Line2D([0],[0], color='#ffb8b8', lw=1.5, label='transit_L1'),
        Line2D([0],[0], color='#ff6666', lw=2.0, label='insp corridor'),
        Line2D([0],[0], color='#44cc44', lw=0.6, linestyle='dashed', label='ramp_up'),
        Line2D([0],[0], color='#44aaff', lw=0.6, linestyle='dashed', label='ramp_down'),
        Line2D([0],[0], color='k',        lw=2.0, label='power line'),
        Line2D([0],[0], marker='*', color='lime',  markersize=12, linestyle='None', label='portal'),
        Line2D([0],[0], marker='^', color='gold',  markersize=10, linestyle='None', label='Station'),
        Line2D([0],[0], marker='o', color='royalblue', markersize=8, linestyle='None', label='UAV start'),
        Line2D([0],[0], marker='.', color='#22cc44',  markersize=8, linestyle='None', label='Tower task'),
        Line2D([0],[0], marker='.', color='#cc4422',  markersize=8, linestyle='None', label='Span task'),
    ], loc='upper left', fontsize=8, ncol=2, framealpha=0.85,
       bbox_to_anchor=(1.04, 1), borderaxespad=0)

    ax2.set_xlim(xlim); ax2.set_ylim(ylim)
    ax2.set_xlabel('X (m)', fontsize=11)
    ax2.set_ylabel('Y (m)', fontsize=11)
    ax2.set_title(f'XY Projection  —  {len(sc["power_lines"])} lines, '
                   f'{len(sc["spans_per_line"][0])} spans, {n_pt}pt/{len(tasks)-n_pt}ln',
                   fontsize=12, fontweight='bold')
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)

    # 添加 220kV 参数注释框
    param_text = (
        f'220kV Parameters:\n'
        f'Span: {cfg.get("SPAN_MEAN", 330):.0f}±{cfg.get("SPAN_STD", 40):.0f}m  '
        f'[{cfg.get("SPAN_CLIP", (260, 420))[0]}-{cfg.get("SPAN_CLIP", (260, 420))[1]}m]\n'
        f'Corridor offset: {cfg.get("CORRIDOR_SIDE_OFFSET", 12):.0f}m  '
        f'Width: {cfg.get("CORRIDOR_WIDTH_220", 42):.0f}m\n'
        f'L1 height: {cfg.get("CORRIDOR_Z_TRANSIT_L1", 100):.0f}m  '
        f'L0 height: {cfg.get("CORRIDOR_Z_LOWER_GRID", 25):.0f}m\n'
        f'Inspect above: {cfg.get("CORRIDOR_Z_INSPECT_ABOVE", 15):.0f}m  '
        f'Portal every: {cfg.get("PORTAL_EVERY_N_SPANS", 3)} spans'
    )
    ax2.text(0.02, 0.02, param_text, transform=ax2.transAxes,
             fontsize=7, verticalalignment='bottom',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    plt.tight_layout()
    fig_path = os.path.join(out_dir, f'scenario_220kv_{args.scale}.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f'  Visualization saved -> {fig_path}')
    print(f'  [INFO] Close the figure window to exit.')
    plt.show()
