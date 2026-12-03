# =============================================================================
# env/metrics_collector.py
# JUTACS 训练指标收集器 —— 实时记录每个 step / episode / epoch 的详细数据
#
# 使用方法
# --------
#   collector = MetricsCollector(env_cfg)
#
#   # 每 step 后:
#   collector.record_step(action_idx, reward, done, env)
#
#   # 每个 episode 后:
#   collector.record_episode()
#
#   # 每个 epoch 后:
#   collector.get_epoch_summary()     # dict, 用于写 CSV
#   collector.reset_epoch()
#
#   # 评估 episode 后:
#   collector.save_eval_episode(epoch, episode_id, seed, stats, out_dir)
# =============================================================================

import os
import json
import time
import csv
import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict

from core.objective_terms import compute_tw_penalty

@dataclass
class StepRecord:
    """单步记录"""
    step_global:     int      = 0
    step_in_episode: int      = 0
    action_type:     str      = ""   # "task" | "station"
    action_idx:       int      = 0
    reward_raw:       float    = 0.0
    reward_base:      float    = 0.0
    reward_late:      float    = 0.0
    reward_wait:      float    = 0.0
    reward_fallback:  float    = 0.0
    reward_queue:     float    = 0.0
    reward_miss:      float    = 0.0
    tasks_done:       int      = 0
    tasks_assigned:   int      = 0
    tasks_total:      int      = 0
    current_tau:      float    = 0.0
    current_uav:      int      = 0
    uav_battery_0:    float    = 0.0
    uav_battery_1:    float    = 0.0
    uav_battery_2:    float    = 0.0
    episode_done:      bool     = False
    wait_time:        float    = 0.0
    conflict_resolved: bool    = True


@dataclass
class EpisodeRecord:
    """单个 episode 的汇总记录"""
    episode_id:          int     = 0
    total_reward:        float   = 0.0
    episode_time:         float   = 0.0
    tasks_done:           int     = 0
    tasks_total:          int     = 0
    steps:                int     = 0
    # 奖励分解
    reward_base_sum:      float   = 0.0
    reward_late_sum:      float   = 0.0
    reward_wait_sum:      float   = 0.0
    reward_fallback_sum:   float   = 0.0
    reward_queue_sum:     float   = 0.0
    reward_miss_sum:      float   = 0.0
    # UAV 级别
    uav_metrics:          List[Dict] = field(default_factory=list)
    # 下层求解器
    lower_solver_stats:   Dict = field(default_factory=dict)
    # 动作序列
    action_sequence:      List[int] = field(default_factory=list)
    task_sequence:        List[int] = field(default_factory=list)


class MetricsCollector:
    """
    统一指标收集器。

    设计原则：
    * 零侵入：不在 JUTACSEnv 中添加字段，只在训练主循环中调用
    * 实时 flush：每 epoch 结束后立即写入磁盘，崩溃可恢复
    * 详细 JSON + 批量 CSV：粒度可控
    """

    def __init__(self, env_cfg: dict):
        self.cfg = env_cfg
        self.N = env_cfg.get('NUM_TASKS', 20)
        self.M = env_cfg.get('NUM_STATIONS', 3)
        self.K = env_cfg.get('NUM_UAVS', 3)

        # 全局步数计数器
        self._step_global = 0
        # episode 内步数
        self._step_in_episode = 0
        # 当前 episode 正在记录的步
        self._current_episode_steps: List[StepRecord] = []

        # episode 汇总（每个完整 episode）
        self._episodes: List[EpisodeRecord] = []

        # epoch 级别汇总（当前 epoch 内的所有 episode）
        self._epoch_episode_rewards: List[float] = []
        self._epoch_episode_tasks_done: List[int] = []
        self._epoch_reward_base_sum = 0.0
        self._epoch_reward_late_sum = 0.0
        self._epoch_reward_wait_sum = 0.0
        self._epoch_reward_fallback_sum = 0.0
        self._epoch_reward_queue_sum = 0.0
        self._epoch_reward_miss_sum = 0.0
        self._epoch_wait_times: List[float] = []

        # UAV epoch 汇总（每个 epoch 结束时由 run_episode 填入）
        self._epoch_uav_metrics: List[Dict] = []

        # 下层求解器 epoch 统计
        self._epoch_lower_stats: Dict = {}

        # 当前 episode 的逐奖励分解（用于快速累加）
        self._cur_ep_reward_base = 0.0
        self._cur_ep_reward_late = 0.0
        self._cur_ep_reward_wait = 0.0
        self._cur_ep_reward_fallback = 0.0
        self._cur_ep_reward_queue = 0.0
        self._cur_ep_reward_miss = 0.0
        self._cur_ep_actions: List[int] = []
        self._cur_ep_tasks: List[int] = []

        # 奖励函数参数（用于奖励分解）
        self._TASK_REWARD_BASE = float(env_cfg.get('TASK_REWARD_BASE', 10.0))
        self._TASK_PENALTY_LATE = float(env_cfg.get('TASK_PENALTY_LATE', -5.0))
        self._TASK_PENALTY_MISS = float(env_cfg.get('TASK_PENALTY_MISS', -20.0))
        self._WAIT_PENALTY_COEF = float(env_cfg.get('WAIT_PENALTY_COEF', 0.05))
        self._CONFLICT_FALLBACK_PENALTY = float(env_cfg.get('CONFLICT_FALLBACK_PENALTY', -2.0))
        self._QUEUE_PENALTY_COEF = float(env_cfg.get('QUEUE_PENALTY_COEF', 1.0))

    # ─────────────────────────────────────────────────────────────────
    # 公开 API：每 step 调用
    # ─────────────────────────────────────────────────────────────────

    def record_step(
        self,
        action_idx: int,
        reward_raw: float,
        done: bool,
        env,
        last_seg: Optional[Dict] = None,
        is_episode_end: bool = False,
        miss_penalty: float = 0.0,
    ):
        """
        在 env.step() 之后调用，记录单步数据。

        Parameters
        ----------
        action_idx   : DRL 输出的动作索引
        reward_raw   : env.step() 返回的原始奖励
        done         : env.step() 返回的 done 标志
        env          : JUTACSEnv 实例（从中读取状态）
        last_seg     : 下层求解器返回的路径段 dict（可为 None）
        is_episode_end: 是否为 episode 结束步（此时有 miss_penalty）
        miss_penalty : episode 结束时追加的未完成任务惩罚量
        """
        # ── 动作类型 ──
        if action_idx < self.N:
            action_type = "task"
            self._cur_ep_actions.append(action_idx)
            self._cur_ep_tasks.append(action_idx)
        else:
            action_type = "station"
            self._cur_ep_actions.append(action_idx)

        # ── 奖励分解 ──
        r_base = 0.0
        r_late = 0.0
        r_wait = 0.0
        r_fallback = 0.0
        r_queue = 0.0
        r_miss = 0.0

        if action_type == "task" and last_seg is not None:
            task = env.tasks_info[action_idx]
            srv = float(task[6])
            tw_e = float(task[7])
            tw_l = float(task[8])
            priority = float(task[10]) if len(task) > 10 else 1.0

            arrival_time = last_seg.get('arrive_time', 0.0)
            total_wait = last_seg.get('wait_time', 0.0)
            conflict_resolved = last_seg.get('conflict_resolved', True)

            if arrival_time <= tw_l:
                r_base = self._TASK_REWARD_BASE * priority
            r_late = -compute_tw_penalty(arrival_time, tw_e, tw_l, priority, self.cfg)
            # 等待惩罚
            r_wait = -self._WAIT_PENALTY_COEF * total_wait
            # fallback 惩罚
            if not conflict_resolved:
                r_fallback = self._CONFLICT_FALLBACK_PENALTY

            self._cur_ep_reward_base += r_base
            self._cur_ep_reward_late += r_late
            self._cur_ep_reward_wait += r_wait
            self._cur_ep_reward_fallback += r_fallback

        elif action_type == "station":
            # 飞基站惩罚：在 fly_to_station 中直接计算
            # 这里只能记录原始奖励，详细的排队惩罚需要从 env 中获取
            r_queue = reward_raw  # 飞基站时原始奖励就是排队惩罚

        # 未完成惩罚（episode 结束时追加）
        if is_episode_end:
            r_miss = miss_penalty
            self._cur_ep_reward_miss += r_miss

        # ── 记录 ──
        step_record = StepRecord(
            step_global=self._step_global,
            step_in_episode=self._step_in_episode,
            action_type=action_type,
            action_idx=action_idx,
            reward_raw=reward_raw,
            reward_base=r_base,
            reward_late=r_late,
            reward_wait=r_wait,
            reward_fallback=r_fallback,
            reward_queue=r_queue,
            reward_miss=r_miss,
            tasks_done=int(env.task_done.sum()),
            tasks_assigned=int(env.task_assigned.sum()),
            tasks_total=self.N,
            current_tau=float(env.tau),
            current_uav=int(env.current_uav),
            uav_battery_0=float(env.uav_battery[0]) if self.K > 0 else 0.0,
            uav_battery_1=float(env.uav_battery[1]) if self.K > 1 else 0.0,
            uav_battery_2=float(env.uav_battery[2]) if self.K > 2 else 0.0,
            episode_done=done,
            wait_time=last_seg.get('wait_time', 0.0) if last_seg else 0.0,
            conflict_resolved=last_seg.get('conflict_resolved', True) if last_seg else True,
        )

        self._current_episode_steps.append(step_record)
        self._step_global += 1
        self._step_in_episode += 1
        self._epoch_wait_times.append(last_seg.get('wait_time', 0.0) if last_seg else 0.0)

        return step_record

    def record_episode_end(self, total_reward: float, episode_time: float,
                           tasks_done: int, env):
        """
        在 episode 结束时调用，创建 EpisodeRecord。
        """
        # ── UAV 级别指标 ──
        uav_metrics = []
        for k in range(self.K):
            segs = env.uav_flight_segments[k]
            tasks_by_uav = sum(1 for s in segs if s.get('task_idx', -1) >= 0)
            total_flight = sum(s.get('flight_time_1', 0.0) + s.get('flight_time_2', 0.0)
                               for s in segs)
            total_wait_k = sum(s.get('wait_time', 0.0) for s in segs)
            n_conflicts = sum(1 for s in segs if not s.get('conflict_resolved', True))
            n_fallbacks = sum(1 for s in segs if not s.get('conflict_resolved', True))
            total_energy = sum(s.get('energy', 0.0) for s in segs)
            final_bat = float(env.uav_battery[k]) if k < len(env.uav_battery) else 0.0

            uav_metrics.append({
                'uav_id': k,
                'tasks_by_uav': tasks_by_uav,
                'total_flight_time': round(total_flight, 2),
                'total_wait_time': round(total_wait_k, 2),
                'n_conflicts': n_conflicts,
                'n_fallbacks': n_fallbacks,
                'total_energy': round(total_energy, 2),
                'final_battery': round(final_bat, 2),
            })

        # ── 下层求解器统计 ──
        lower_stats = {}
        if env.lower_solver is not None:
            lower_stats = env.lower_solver.stats()
            # 清理非 JSON 兼容字段
            lower_stats = {k: v for k, v in lower_stats.items()
                           if isinstance(v, (int, float, bool, str, type(None)))}

        ep_record = EpisodeRecord(
            episode_id=len(self._episodes),
            total_reward=total_reward,
            episode_time=episode_time,
            tasks_done=tasks_done,
            tasks_total=self.N,
            steps=self._step_in_episode,
            reward_base_sum=self._cur_ep_reward_base,
            reward_late_sum=self._cur_ep_reward_late,
            reward_wait_sum=self._cur_ep_reward_wait,
            reward_fallback_sum=self._cur_ep_reward_fallback,
            reward_queue_sum=self._cur_ep_reward_queue,
            reward_miss_sum=self._cur_ep_reward_miss,
            uav_metrics=uav_metrics,
            lower_solver_stats=lower_stats,
            action_sequence=self._cur_ep_actions.copy(),
            task_sequence=self._cur_ep_tasks.copy(),
        )

        self._episodes.append(ep_record)

        # epoch 级别累加
        self._epoch_episode_rewards.append(total_reward)
        self._epoch_episode_tasks_done.append(tasks_done)
        self._epoch_reward_base_sum += self._cur_ep_reward_base
        self._epoch_reward_late_sum += self._cur_ep_reward_late
        self._epoch_reward_wait_sum += self._cur_ep_reward_wait
        self._epoch_reward_fallback_sum += self._cur_ep_reward_fallback
        self._epoch_reward_queue_sum += self._cur_ep_reward_queue
        self._epoch_reward_miss_sum += self._cur_ep_reward_miss

        # 重置 episode 状态
        self._reset_episode_state()

    def _reset_episode_state(self):
        """重置单个 episode 的临时状态"""
        self._step_in_episode = 0
        self._current_episode_steps.clear()
        self._cur_ep_reward_base = 0.0
        self._cur_ep_reward_late = 0.0
        self._cur_ep_reward_wait = 0.0
        self._cur_ep_reward_fallback = 0.0
        self._cur_ep_reward_queue = 0.0
        self._cur_ep_reward_miss = 0.0
        self._cur_ep_actions.clear()
        self._cur_ep_tasks.clear()

    # ─────────────────────────────────────────────────────────────────
    # 公开 API：epoch 级别
    # ─────────────────────────────────────────────────────────────────

    def set_epoch_uav_metrics(self, uav_metrics: List[Dict]):
        """由训练主循环在 eval 后设置 UAV 汇总指标"""
        self._epoch_uav_metrics = uav_metrics

    def set_epoch_lower_stats(self, lower_stats: Dict):
        """由训练主循环在 eval 后设置下层求解器统计"""
        self._epoch_lower_stats = lower_stats

    def get_epoch_summary(self, epoch: int) -> Dict[str, Any]:
        """
        返回当前 epoch 的汇总 dict（用于写 CSV）。
        """
        n = len(self._epoch_episode_rewards)
        rewards = np.array(self._epoch_episode_rewards) if n > 0 else np.array([0.0])

        return {
            # 训练指标
            'epoch': epoch,
            'reward_mean': float(np.mean(rewards)) if n > 0 else 0.0,
            'reward_std': float(np.std(rewards)) if n > 1 else 0.0,
            'reward_min': float(np.min(rewards)) if n > 0 else 0.0,
            'reward_max': float(np.max(rewards)) if n > 0 else 0.0,
            'tasks_done_mean': (
                float(np.mean(self._epoch_episode_tasks_done)) if n > 0 else 0.0
            ),
            'tasks_total': self.N,
            # 奖励分解
            'reward_base_sum': round(self._epoch_reward_base_sum, 4),
            'reward_late_sum': round(self._epoch_reward_late_sum, 4),
            'reward_wait_sum': round(self._epoch_reward_wait_sum, 4),
            'reward_fallback_sum': round(self._epoch_reward_fallback_sum, 4),
            'reward_queue_sum': round(self._epoch_reward_queue_sum, 4),
            'reward_miss_sum': round(self._epoch_reward_miss_sum, 4),
            # 等待时间
            'mean_wait_per_step': (
                float(np.mean(self._epoch_wait_times)) if self._epoch_wait_times else 0.0
            ),
            'total_wait_time': round(sum(self._epoch_wait_times), 2),
        }

    def reset_epoch(self):
        """重置 epoch 状态（每个 epoch 开始时调用）"""
        self._epoch_episode_rewards.clear()
        self._epoch_episode_tasks_done.clear()
        self._epoch_reward_base_sum = 0.0
        self._epoch_reward_late_sum = 0.0
        self._epoch_reward_wait_sum = 0.0
        self._epoch_reward_fallback_sum = 0.0
        self._epoch_reward_queue_sum = 0.0
        self._epoch_reward_miss_sum = 0.0
        self._epoch_wait_times.clear()
        self._epoch_uav_metrics.clear()
        self._epoch_lower_stats.clear()

    # ─────────────────────────────────────────────────────────────────
    # 公开 API：eval episode JSON
    # ─────────────────────────────────────────────────────────────────

    @staticmethod
    def save_eval_episode(
        epoch: int,
        episode_id: int,
        seed: int,
        stats: Dict,
        out_dir: str,
    ):
        """
        将单个 eval episode 的详细数据保存为 JSON 文件。

        Parameters
        ----------
        epoch      : 当前训练 epoch
        episode_id : eval 中的 episode 序号 (0-based)
        seed       : 本次 eval 的随机种子
        stats      : run_episode() 返回的完整 dict
        out_dir    : 输出目录（通常是 out_dir/eval_episodes/）
        """
        os.makedirs(out_dir, exist_ok=True)
        fname = f"epoch_{epoch:05d}_ep{episode_id:02d}.json"
        fpath = os.path.join(out_dir, fname)

        # 序列化
        data = {
            'epoch': epoch,
            'episode_id': episode_id,
            'seed': seed,
            'total_reward': float(stats.get('total_reward', 0.0)),
            'episode_time': float(stats.get('episode_time', 0.0)),
            'tasks_done': int(stats.get('tasks_done', 0)),
            'tasks_total': int(stats.get('tasks_total', 0)),
            'steps': int(stats.get('steps', 0)),
            'completion_rate': (
                float(stats.get('tasks_done', 0)) / max(stats.get('tasks_total', 1), 1)
            ),
            # 奖励组成
            'reward_components': stats.get('reward_components', {}),
            # UAV 指标
            'uav_metrics': stats.get('uav_metrics', []),
            # 下层求解器
            'lower_solver_stats': stats.get('lower_solver_stats', {}),
            # 动作序列
            'action_sequence': stats.get('action_sequence', []),
            'task_sequence': stats.get('task_sequence', []),
            'routes': stats.get('routes', []),
            'foj': float(stats.get('foj', 0.0)) if 'foj' in stats else None,
            'foj_breakdown': stats.get('foj_breakdown', {}),
            # 时间戳
            'saved_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        }

        with open(fpath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    # ─────────────────────────────────────────────────────────────────
    # CSV 写入工具
    # ─────────────────────────────────────────────────────────────────

    @staticmethod
    def write_csv_headers(csv_path: str, fieldnames: List[str]):
        """写入 CSV 表头（如果文件不存在）"""
        if not os.path.exists(csv_path):
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()

    @staticmethod
    def append_csv_row(csv_path: str, row: Dict):
        """追加一行到 CSV"""
        with open(csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writerow(row)
