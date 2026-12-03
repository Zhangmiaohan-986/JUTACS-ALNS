"""Structured scenario wrapper converting raw 220-kV corridor data into JUTACS arrays."""

# ── sys.path 设置 ─────────────────────────────────────────────────────────
import sys as _sys, os as _os
_project = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_parent  = _os.path.dirname(_project)
if _parent not in _sys.path:
    _sys.path.insert(0, _parent)
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
from typing import Dict, List, Optional
from env.scenario import generate_scenario
from env.micro_planner import MicroPlanner


# ---------------------------------------------------------------------------
# 延迟导入 networkx isolates（必须在 ScenarioEnv 类之前定义）
# ---------------------------------------------------------------------------
def nx_isolates(G):
    try:
        import networkx as nx
        return list(nx.isolates(G))
    except Exception:
        return []


class ScenarioEnv:
    """
    场景数据容器 + 辅助方法。

    职责
    ----
    1. 调用 generate_scenario() 生成原始数据
    2. 持有 MicroPlanner（NetworkX 图 + A*）
    3. 提供任务/基站/无人机的结构化访问接口
    4. 提供场景合理性校验（validate()）

    数据字段
    --------
    tasks_info       : ndarray [N, 11]  (entry_xyz, exit_xyz, srv, tw_e, tw_l, line_id, priority)
    stations_info    : ndarray [M, 4]   基站坐标 + capacity
    uav_init_pos     : ndarray [K, 3]   无人机初始位置
    uav_init_battery : ndarray [K]      无人机初始电量
    power_lines      : List[ndarray]    电网折线（可视化用）
    graph_nodes      : ndarray [V, 3]   路网节点坐标
    graph_edges      : List[Tuple]      路网边 (src, dst, edge_type)
    task_node_ids    : ndarray [N, 2]   任务挂载的走廊边节点 (src, dst)
    task_graph_nodes : ndarray [N, 2]   任务 entry/exit 对应图节点
    station_node_ids : ndarray [M]      基站对应图节点
    active_task_edges: set              有任务覆盖的走廊边集合
    planner          : MicroPlanner     NetworkX 图 + A* 寻路器
    """

    def __init__(self, config: dict, rng: Optional[np.random.Generator] = None):
        self.config = config
        self._rng   = rng if rng is not None else np.random.default_rng(
            config.get('SEED', 42)
        )
        self._data: Dict = {}
        self.planner: Optional[MicroPlanner] = None
        self._generate()

    # ─────────────────────────────────────────────────────────────────────────
    # 公开接口
    # ─────────────────────────────────────────────────────────────────────────

    def reset(self, seed: Optional[int] = None) -> 'ScenarioEnv':
        """重新生成场景（每个 episode 调用一次）。"""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._generate()
        return self

    def validate(self) -> List[str]:
        """
        校验场景合理性，返回警告列表（空列表表示全部通过）。

        检查项
        ------
        1. 任务数与图中巡检边数匹配
        2. 所有任务服务时间 < MAX_FLIGHT_TIME
        3. 基站节点在图中存在
        4. 图连通性：检查是否有孤立节点
        5. NetworkX 图节点/边数与原始数据一致
        """
        warnings = []
        N  = self.config['NUM_TASKS']
        M  = self.config['NUM_STATIONS']
        max_ft = self.config.get('MAX_FLIGHT_TIME', 2400.0)
        G  = self.planner.G

        # 1. 任务数
        if len(self.tasks_info) != N:
            warnings.append(f'tasks_info rows {len(self.tasks_info)} != NUM_TASKS {N}')

        # 1b. 维度强制校验
        if self.tasks_info.shape[1] < 11:
            warnings.append(f'tasks_info columns {self.tasks_info.shape[1]} < 11，缺少 line_id 或 priority 列')
        if self.stations_info.shape[1] < 4:
            warnings.append(f'stations_info columns {self.stations_info.shape[1]} < 4，缺少 capacity 列')

        # 2. 服务时间上限
        srv_times = self.tasks_info[:, 6]
        over = int((srv_times > max_ft).sum())
        if over:
            warnings.append(f'{over} tasks have service_time > MAX_FLIGHT_TIME ({max_ft}s)')

        # 3. 基站节点存在于图中
        V = len(self.graph_nodes)
        for m, nid in enumerate(self.station_node_ids):
            if int(nid) not in G.nodes:
                warnings.append(f'Station {m} node_id {nid} not in NetworkX graph')

        # 4. 孤立节点
        isolated = list(nx_isolates(G))
        if isolated:
            warnings.append(f'{len(isolated)} isolated nodes in graph: {isolated[:5]}...')

        # 5. 图规模一致性
        if G.number_of_nodes() != V:
            warnings.append(
                f'NetworkX nodes {G.number_of_nodes()} != graph_nodes array len {V}'
            )
        if G.number_of_edges() != len(self.graph_edges):
            warnings.append(
                f'NetworkX edges {G.number_of_edges()} != graph_edges list len '
                f'{len(self.graph_edges)} (may differ if undirected dedup is expected)'
            )

        return warnings

    def print_summary(self):
        """打印场景统计摘要。"""
        N  = len(self.tasks_info)
        n_pt = int((np.linalg.norm(
            self.tasks_info[:, 0:3] - self.tasks_info[:, 3:6], axis=1
        ) < 1.0).sum())
        srv  = self.tasks_info[:, 6]
        tw_span = self.tasks_info[:, 8] - self.tasks_info[:, 7]
        G    = self.planner.G

        print('\n' + '='*66)
        print(f'  Scenario Summary')
        print(f'  Tasks          : {N:4d}  (point={n_pt}, line={N-n_pt})')
        print(f'  Service time   : min={srv.min():.1f}s  mean={srv.mean():.1f}s  '
              f'max={srv.max():.1f}s')
        print(f'  Time window    : mean_span={tw_span.mean():.1f}s')
        print(f'  Stations       : {len(self.stations_info)}')
        print(f'  Power lines    : {len(self.power_lines)}')
        print(f'  Graph nodes    : {len(self.graph_nodes)}')
        print(f'  Graph edges    : {len(self.graph_edges)}')
        print(f'  NX nodes       : {G.number_of_nodes()}')
        print(f'  NX edges       : {G.number_of_edges()}')
        # 边类型统计
        cnt: Dict[str, int] = {}
        for _, _, t in self.graph_edges:
            cnt[t] = cnt.get(t, 0) + 1
        print('  Edge breakdown :')
        for t, c in sorted(cnt.items()):
            print(f'    {t:<26s}: {c}')
        # 校验
        warns = self.validate()
        if warns:
            print('  [WARNINGS]')
            for w in warns:
                print(f'    ⚠  {w}')
        else:
            print('  [OK] All validation checks passed.')
        print('='*66 + '\n')

    # ─────────────────────────────────────────────────────────────────────────
    # 属性快捷访问
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def tasks_info(self) -> np.ndarray:
        return self._data['tasks_info']

    @property
    def stations_info(self) -> np.ndarray:
        return self._data['stations_info']

    @property
    def uav_init_pos(self) -> np.ndarray:
        return self._data['uav_init_pos']

    @property
    def uav_init_battery(self) -> np.ndarray:
        return self._data['uav_init_battery']

    @property
    def power_lines(self) -> List:
        return self._data['power_lines']

    @property
    def graph_nodes(self) -> np.ndarray:
        return self._data['graph_nodes']

    @property
    def graph_edges(self) -> List:
        return self._data['graph_edges']

    @property
    def task_node_ids(self) -> np.ndarray:
        return self._data['task_node_ids']

    @property
    def task_graph_nodes(self) -> np.ndarray:
        return self._data.get('task_graph_nodes', np.zeros((len(self.tasks_info), 2), dtype=np.int32))

    @property
    def station_node_ids(self) -> np.ndarray:
        return self._data['station_node_ids']

    @property
    def active_task_edges(self) -> set:
        return self._data.get('active_task_edges', set())

    @property
    def task_required_side(self) -> np.ndarray:
        return self._data.get(
            'task_required_side',
            np.full((len(self.tasks_info),), -1, dtype=np.int8),
        )

    @property
    def task_required_edge_type(self) -> np.ndarray:
        return self._data.get(
            'task_required_edge_type',
            np.array([''] * len(self.tasks_info), dtype=object),
        )

    @property
    def task_line_ids(self) -> np.ndarray:
        return self._data.get(
            'task_line_ids',
            np.asarray(self.tasks_info[:, 9], dtype=np.int32)
            if self.tasks_info.shape[1] > 9
            else np.full((len(self.tasks_info),), -1, dtype=np.int32),
        )

    @property
    def task_span_ids(self) -> np.ndarray:
        return self._data.get(
            'task_span_ids',
            np.full((len(self.tasks_info),), -1, dtype=np.int32),
        )

    @property
    def task_is_side_constrained(self) -> np.ndarray:
        return self._data.get(
            'task_is_side_constrained',
            np.zeros((len(self.tasks_info),), dtype=np.int8),
        )

    @property
    def task_side_demand_mode(self) -> str:
        return str(self._data.get('task_side_demand_mode', 'supply_coupled'))

    @property
    def task_attach_mode(self) -> str:
        return str(self._data.get('task_attach_mode', 'l1_shortcut'))

    @property
    def corridor_ramp_access_mode(self) -> str:
        return str(self._data.get('corridor_ramp_access_mode', 'all'))

    # ─────────────────────────────────────────────────────────────────────────
    # 内部
    # ─────────────────────────────────────────────────────────────────────────

    def _generate(self):
        """调用 generate_scenario 并初始化 MicroPlanner。"""
        self._data  = generate_scenario(self.config, self._rng)
        self.planner = MicroPlanner(self._data, self.config)


# =============================================================================
# 快速自测 / 可视化入口
# =============================================================================
if __name__ == '__main__':
    import sys, os

    # ── 复用顶部已设置的 _project / _parent ──────────────────────────────────
    output_dir = os.path.join(_project, 'output')
    os.makedirs(output_dir, exist_ok=True)

    from configs.scale_configs import get_scale_config
    cfg, _ = get_scale_config('small')

    env = ScenarioEnv(cfg, np.random.default_rng(cfg.get('SEED', 42)))
    env.print_summary()

    # 测试 A* 寻路
    n_nodes = len(env.graph_nodes)
    path, ft, dist = env.planner.find_fastest_path(0, min(10, n_nodes - 1))
    print(f'A* path 0->{min(10, n_nodes-1)}: {len(path)} hops, {ft:.1f}s, {dist:.1f}m')

    # ── 3D 可视化 ──────────────────────────────────────────────────────────
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    plt.rcParams['font.size'] = 9

    fig = plt.figure(figsize=(18, 7))
    fig.suptitle(f'JUTACS Scenario — N={cfg["NUM_TASKS"]} Tasks  M={cfg["NUM_STATIONS"]} Stations  K={cfg["NUM_UAVS"]} UAVs', fontsize=13)

    # 左图：3D 走廊网络 + 任务 + 基站
    ax1 = fig.add_subplot(121, projection='3d')
    G = env.planner.G

    # 边颜色映射
    edge_color_map = {
        'transit_L0':       '#aaaaff',
        'transit_L1':       '#ffaaaa',
        'lo_vertical':      '#cccccc',
        'corridor_inspect': '#ff4444',
        'corridor_ramp_up':   '#44ff44',
        'corridor_ramp_down': '#44aaff',
        'corridor_avoid_up':  '#ff44ff',
        'corridor_avoid_down':'#ffaa44',
    }

    for u, v, d in G.edges(data=True):
        pu = G.nodes[u]['pos']
        pv = G.nodes[v]['pos']
        c  = edge_color_map.get(d.get('edge_type', ''), '#888888')
        lw = 1.2 if 'corridor' in d.get('edge_type', '') else 0.5
        ax1.plot([pu[0], pv[0]], [pu[1], pv[1]], [pu[2], pv[2]],
                 color=c, linewidth=lw, alpha=0.7)

    # 基站节点
    for m, nid in enumerate(env.station_node_ids):
        p = G.nodes[int(nid)]['pos']
        ax1.scatter(*p, color='gold', s=120, marker='^', zorder=10, edgecolors='k')
        ax1.text(p[0], p[1], p[2] + 5, f'S{m}', fontsize=8, color='darkgoldenrod')

    # 无人机初始位置
    for k, pos in enumerate(env.uav_init_pos):
        ax1.scatter(*pos, color='blue', s=80, marker='o', zorder=11, edgecolors='white')
        ax1.text(pos[0], pos[1], pos[2] + 5, f'U{k}', fontsize=8, color='navy')

    # 任务节点（entry / exit）
    span = np.linalg.norm(env.tasks_info[:,0:3] - env.tasks_info[:,3:6], axis=1)
    is_point = span < 1.0

    for i in range(len(env.tasks_info)):
        entry = env.tasks_info[i, 0:3]
        exit  = env.tasks_info[i, 3:6]
        c = '#22cc44' if is_point[i] else '#cc4422'
        ax1.scatter(*entry, color=c, s=40, marker='.')
        ax1.scatter(*exit,  color=c, s=40, marker='x')
        ax1.plot([entry[0], exit[0]], [entry[1], exit[1]], [entry[2], exit[2]],
                 color=c, linewidth=1.0, alpha=0.6)
        ax1.text(entry[0], entry[1], entry[2] + 3, str(i), fontsize=6, color=c)

    # 图例（全英文，避免中文字体依赖）
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='#aaaaff', linewidth=1.2, label='transit_L0 (Ground layer)'),
        Line2D([0], [0], color='#ffaaaa', linewidth=1.2, label='transit_L1 (High-speed layer)'),
        Line2D([0], [0], color='#ff4444', linewidth=1.2, label='corridor_inspect (Inspection)'),
        Line2D([0], [0], color='#44ff44', linewidth=1.2, label='ramp_up'),
        Line2D([0], [0], color='#44aaff', linewidth=1.2, label='ramp_down'),
        Line2D([0], [0], marker='^', color='gold',     markersize=10, linestyle='None', label='Station'),
        Line2D([0], [0], marker='o', color='blue',     markersize=8,  linestyle='None', label='UAV'),
        Line2D([0], [0], marker='.', color='#22cc44',  markersize=8,  linestyle='None', label='Point task'),
        Line2D([0], [0], marker='.', color='#cc4422',  markersize=8,  linestyle='None', label='Line task'),
    ]
    ax1.legend(handles=legend_elements, loc='upper left', fontsize=7,
               ncol=2, framealpha=0.8)

    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title('3D Corridor Network + Tasks + Stations + UAVs')

    # 右图：XY 平面投影（更直观）
    ax2 = fig.add_subplot(122)
    Lx, Ly, _ = cfg['MAP_SIZE']

    for u, v, d in G.edges(data=True):
        pu = G.nodes[u]['pos']
        pv = G.nodes[v]['pos']
        c  = edge_color_map.get(d.get('edge_type', ''), '#888888')
        lw = 1.0 if 'corridor' in d.get('edge_type', '') else 0.3
        ax2.plot([pu[0], pv[0]], [pu[1], pv[1]], color=c, linewidth=lw, alpha=0.5)

    # 基站
    for m, nid in enumerate(env.station_node_ids):
        p = G.nodes[int(nid)]['pos']
        ax2.scatter(p[0], p[1], color='gold', s=120, marker='^', zorder=10, edgecolors='k')
        ax2.text(p[0]+5, p[1]+5, f'S{m}', fontsize=9, color='darkgoldenrod', zorder=11)

    # 无人机
    for k, pos in enumerate(env.uav_init_pos):
        ax2.scatter(pos[0], pos[1], color='blue', s=80, marker='o', zorder=10, edgecolors='white')
        ax2.text(pos[0]+5, pos[1]+5, f'U{k}', fontsize=9, color='navy', zorder=11)

    # 任务
    for i in range(len(env.tasks_info)):
        entry = env.tasks_info[i, 0:3]
        exit  = env.tasks_info[i, 3:6]
        c = '#22cc44' if is_point[i] else '#cc4422'
        ax2.plot([entry[0], exit[0]], [entry[1], exit[1]], color=c, linewidth=1.5, alpha=0.7)
        mid = (entry[:2] + exit[:2]) / 2
        ax2.text(mid[0], mid[1], str(i), fontsize=6, color=c, ha='center', va='bottom')

    # 电网折线（配电线路走廊）
    for line_pts in env.power_lines:
        pts = np.array(line_pts)
        ax2.plot(pts[:, 0], pts[:, 1], 'k--', linewidth=0.8, alpha=0.4, label='Power line')

    ax2.set_xlim(0, Lx)
    ax2.set_ylim(0, Ly)
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title('XY Plane — Corridor Network + Task Assignment')
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'scenario_vis.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f'\nVisualization saved -> {fig_path}')
    plt.show()
