# =============================================================================
# env/micro_planner.py
# 微观物理引擎：负责将场景数据转化为 NetworkX 图，并提供 3D A* 寻路与能量计算
# =============================================================================

import numpy as np
import networkx as nx
from typing import Tuple, List, Dict

class MicroPlanner:
    def __init__(self, scenario_data: dict, config: dict):
        """
        初始化微观规划器，构建 NetworkX 全局图。
        在每个 Episode 的 reset() 阶段被调用一次。
        """
        self.config = config
        self.nodes = scenario_data['graph_nodes']
        self.edges = scenario_data['graph_edges']
        
        # 提取物理参数
        self.v_inspect = config.get('V_INSPECT_SPEED', 5.0)
        self.v_transit = config.get('V_TRANSIT_SPEED', 15.0)
        
        # 构建图
        self.G = self._build_networkx_graph()

    def _build_networkx_graph(self) -> nx.Graph:
        """
        将原始节点和边转化为带有物理属性的 NetworkX 无向图。
        """
        G = nx.Graph()
        
        # 1. 添加节点及其空间坐标属性
        for i, pos in enumerate(self.nodes):
            G.add_node(i, pos=pos)
            
        # 2. 添加边及其物理属性
        for src, dst, e_type in self.edges:
            p1 = self.nodes[src]
            p2 = self.nodes[dst]
            
            # 计算欧氏距离
            dist = float(np.linalg.norm(p1 - p2))
            
            # 根据走廊类型分配速度限制
            # 只有在 inspection 类型的走廊上才必须低速巡检
            if 'insp' in e_type:
                speed = self.v_inspect
            else:
                speed = self.v_transit
                
            # 计算通过该条边所需的理论最短时间 (秒)
            time_weight = dist / speed
            
            # 存入图中
            G.add_edge(src, dst, 
                       edge_type=e_type, 
                       distance=dist, 
                       speed_limit=speed, 
                       time_weight=time_weight)
        return G

    def _heuristic(self, n1: int, n2: int) -> float:
        """
        A* 算法的启发式函数 (Heuristic)。
        估算从 n1 到 n2 的最少剩余时间。
        为了保证 A* 找到最优解（Admissible），启发式估计的时间不能大于实际时间。
        因此使用直线距离除以系统最大速度。
        """
        p1 = self.G.nodes[n1]['pos']
        p2 = self.G.nodes[n2]['pos']
        dist = np.linalg.norm(p1 - p2)
        return float(dist / self.v_transit)

    def find_fastest_path(self, start_idx: int, target_idx: int) -> Tuple[List[int], float, float]:
        """
        使用 A* 算法在路网中寻找耗时最短的路径。
        
        Parameters:
            start_idx: 起点节点的索引
            target_idx: 终点节点的索引
            
        Returns:
            path: 途经节点的索引列表 [start_idx, ..., target_idx]
            total_flight_time: 飞行总耗时 (秒)
            total_distance: 飞行总距离 (米)
        """
        try:
            # 调用 NetworkX 内置的 A* 算法，以 time_weight 为权重
            path = nx.astar_path(self.G, 
                                 source=start_idx, 
                                 target=target_idx, 
                                 heuristic=self._heuristic, 
                                 weight='time_weight')
            
            # 计算该路径的总时间和总距离
            total_flight_time = 0.0
            total_distance = 0.0
            for i in range(len(path) - 1):
                u, v = path[i], path[i+1]
                edge_data = self.G[u][v]
                total_flight_time += edge_data['time_weight']
                total_distance += edge_data['distance']
                
            return path, total_flight_time, total_distance
            
        except nx.NetworkXNoPath:
            # 如果图不连通，返回极大惩罚
            print(f"[Warning] No path found between {start_idx} and {target_idx}!")
            return [], float('inf'), float('inf')

    def calculate_energy(self, flight_time: float, hover_time: float = 0.0) -> float:
        """
        计算总能耗 (后续接入 DRL 的重要惩罚依据)
        目前 A* 阶段 hover_time 默认为 0，后期接入 CBS 时生效。
        """
        p_fly = self.config.get('P_FLY', 1.0)
        p_hov = self.config.get('P_HOV', 3.0)
        return flight_time * p_fly + hover_time * p_hov

    def find_path_with_details(self, start_idx: int, target_idx: int) -> Tuple[List[int], List[str], List[float], List[float]]:
        """
        使用 A* 算法寻找耗时最短路径，并返回每段边的详细信息。

        Returns
        -------
        path_nodes   : 途经节点索引列表 [start, ..., target]
        edge_types   : 每条边的类型列表 ['transit_L1', 'insp_left', ...]
        distances    : 每条边的距离列表 (米)
        times        : 每条边的耗时列表 (秒)
        """
        try:
            path = nx.astar_path(self.G,
                                 source=start_idx,
                                 target=target_idx,
                                 heuristic=self._heuristic,
                                 weight='time_weight')

            edge_types = []
            distances = []
            times = []
            for i in range(len(path) - 1):
                u, v = path[i], path[i+1]
                edge_data = self.G[u][v]
                edge_types.append(edge_data['edge_type'])
                distances.append(edge_data['distance'])
                times.append(edge_data['time_weight'])

            return path, edge_types, distances, times

        except nx.NetworkXNoPath:
            print(f"[Warning] No path found between {start_idx} and {target_idx}!")
            return [], [], [], []

    def interpolate_path(self, path_nodes: List[int], edge_distances: List[float],
                          edge_times: List[float], dt: float = 1.0) -> List[Dict]:
        """
        根据路径信息按 dt 时间间隔插值生成飞行轨迹点。

        Parameters
        ----------
        path_nodes    : 节点索引列表
        edge_distances: 每段边的距离列表
        edge_times    : 每段边的耗时列表
        dt            : 时间采样间隔 (秒)

        Returns
        -------
        List[Dict], 每个元素包含: {'pos': np.array, 't': float, 'node_idx': int}
        """
        if not path_nodes or len(path_nodes) < 2:
            return []

        points = []
        # 起始点
        start_pos = self.nodes[path_nodes[0]]
        points.append({
            'pos': start_pos.copy(),
            't': 0.0,
            'node_idx': path_nodes[0],
            'edge_type': None,
            'segment_idx': -1
        })

        cumulative_time = 0.0

        for seg_idx, (src, dst) in enumerate(zip(path_nodes[:-1], path_nodes[1:])):
            edge_type = self.G[src][dst]['edge_type']
            dist = edge_distances[seg_idx]
            seg_time = edge_times[seg_idx]

            # 根据走廊类型确定速度
            if 'insp' in edge_type:
                speed = self.v_inspect
            else:
                speed = self.v_transit

            src_pos = self.nodes[src]
            dst_pos = self.nodes[dst]

            # 计算需要的采样点数
            # 确保至少采样起点和终点，再加上中间点
            num_samples = max(2, int(np.ceil(seg_time / dt)) + 1)

            for i in range(1, num_samples + 1):
                # 线性插值
                alpha = min(i / num_samples, 1.0)
                pos = src_pos + (dst_pos - src_pos) * alpha

                # 时间 = 累积时间 + 该段内的时间偏移
                t = cumulative_time + alpha * seg_time

                points.append({
                    'pos': pos,
                    't': t,
                    'node_idx': dst if i == num_samples else src,
                    'edge_type': edge_type,
                    'segment_idx': seg_idx
                })

            cumulative_time += seg_time

        return points


# =============================================================================
# 模块级兼容函数（供 jutacs_env.py 直接调用，无需实例化 MicroPlanner）
# =============================================================================

def astar_3d(
    start_pos: np.ndarray,
    end_pos: np.ndarray,
    speed: float,
    p_fly: float,
    p_hov: float,
    service_time: float = 0.0,
) -> Tuple[List, float, float, float]:
    """
    简化版 A* 飞行估算（不依赖图结构，直接计算直线飞行代价）。
    用于 jutacs_env.py 中的快速能耗/时间估算（mask 计算、奖励计算）。

    Parameters
    ----------
    start_pos    : 起点 3D 坐标
    end_pos      : 终点 3D 坐标
    speed        : 飞行速度 (m/s)
    p_fly        : 飞行功率 (单位电量/秒)
    p_hov        : 悬停功率 (单位电量/秒)
    service_time : 到达终点后的悬停/服务时间 (s)

    Returns
    -------
    path          : [start_pos, end_pos]（简化，不含图节点序列）
    flight_time   : 飞行耗时 (s)
    hover_time    : 悬停耗时 = service_time (s)
    energy        : 总能耗 = flight_time * p_fly + hover_time * p_hov
    """
    dist        = float(np.linalg.norm(np.array(end_pos) - np.array(start_pos)))
    flight_time = dist / max(speed, 1e-6)
    hover_time  = service_time
    energy      = flight_time * p_fly + hover_time * p_hov
    path        = [start_pos, end_pos]
    return path, flight_time, hover_time, energy


def compute_charge_time(
    current_battery: float,
    max_battery: float,
    charge_rate: float,
) -> float:
    """
    计算从 current_battery 充满到 max_battery 所需时间 (s)。

    Parameters
    ----------
    current_battery : 当前剩余电量
    max_battery     : 满电电量
    charge_rate     : 充电速率 (电量单位/秒)

    Returns
    -------
    充电时间 (s)，若已满则返回 0。
    """
    deficit = max(0.0, max_battery - current_battery)
    return deficit / max(charge_rate, 1e-6)