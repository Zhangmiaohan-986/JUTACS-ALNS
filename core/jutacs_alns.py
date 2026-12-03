# =============================================================================
# core/jutacs_alns.py
# Upper-level JUTACS-ALNS solver for multi-UAV power-line inspection
# task allocation, route sequencing, and charging scheduling.
# =============================================================================

import math
import random
import time
from collections import deque
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.objective_terms import compute_tw_penalty

try:
    import gurobipy as gp
    from gurobipy import GRB
except Exception:  # pragma: no cover - optional dependency
    gp = None
    GRB = None

from .static_evaluator import (
    execute_routes_in_env,
    precompute_cost_matrix,
    quick_evaluate_routes,
)


class ALNSSolver:
    """ALNS solver with strict static evaluation and domain-aware operators."""

    def __init__(self, env, alns_cfg: Optional[dict] = None, seed: int = 42):
        self.env = env
        self.cfg = env.cfg
        self.K = env.K
        self.N = env.N
        self.M = env.M

        c = dict(alns_cfg or {})
        raw_operator_profile = str(c.get('OPERATOR_PROFILE', 'domain')).lower()
        self.is_xlarge = self.N >= int(c.get('XLARGE_TASK_THRESHOLD', 150))
        self.xlarge_fast_mode = (
            self.__class__ is ALNSSolver
            and self.is_xlarge
            and bool(c.get('XLARGE_FAST_MODE', True))
            and raw_operator_profile in {'domain', 'mixed', 'xlarge_hybrid'}
        )
        if self.xlarge_fast_mode:
            c['OPERATOR_PROFILE'] = 'xlarge_hybrid'
            c['DESTROY_PROFILE'] = 'xlarge_hybrid'
            c['REPAIR_PROFILE'] = 'xlarge_hybrid'
            c['SEARCH_TAIL_BOOST'] = float(c.get('XLARGE_SEARCH_TAIL_BOOST', 1.0))
            c['LOCAL_SEARCH_PASSES'] = int(c.get('XLARGE_LOCAL_SEARCH_PASSES', 1))
            c.setdefault('LIGHT_LOCAL_SEARCH_PASSES', 1)
            c.setdefault('LIGHT_LS_TRIALS', 20)
            c['EXACT_POLISH_INTERVAL'] = 0
            c['EXACT_MAX_Q'] = 0
            c['MICRO_MILP_TIME_LIMIT'] = 0.0
            c.setdefault('SEED_POOL_SIZE', 5)
            c['DESTROY_MIN'] = float(c.get('XLARGE_DESTROY_MIN', 0.03))
            c['DESTROY_MAX'] = float(c.get('XLARGE_DESTROY_MAX', 0.10))
            c.setdefault('RELINK_INTERVAL', 10**9)
            c.setdefault('MID_RESTART_STAG', 10**9)
            c.setdefault('HARD_RESTART_STAG', 10**9)
            c.setdefault('SOFT_RESTART_STAG', 10**9)
            c.setdefault('LARGE_PULSE_PERIOD', 0)
            c.setdefault('USE_LAHC', False)
            c.setdefault('ALLOW_FULL_LOCAL_SEARCH', False)
            c.setdefault('ENABLE_FINAL_POLISH', False)
            c.setdefault('PREP_TIME_FRAC', 0.0)
            c.setdefault('POLISH_TIME_FRAC', 0.0)
            c.setdefault('ENABLE_REPAIR_FALLBACK', False)
            c.setdefault('XLARGE_INSERT_GAP_CAND', 6)
            c.setdefault('XLARGE_RANDOM_INSERT_GAP_CAND', 8)
            c.setdefault('XLARGE_SEED_INSERT_GAP_CAND', 24)
            c.setdefault('XLARGE_SEED_ROUTE_GAP_CAND', 12)
            c.setdefault('XLARGE_MAX_SEQS_PER_GAP', 5)
            c.setdefault('XLARGE_DESTROY_Q_MAX', 12)
            c.setdefault('XLARGE_REGRET_SCAN_CAP', 6)
            c.setdefault('XLARGE_ITERATION_SLACK_SEC', 8.0)
            c.setdefault('XLARGE_REPAIR_EXACT_EVAL', False)
            c.setdefault('XLARGE_REPAIR_EXACT_TOP_K', 6)

        def _name_set(value) -> set:
            if value is None:
                return set()
            if isinstance(value, str):
                return {x.strip() for x in value.split(',') if x.strip()}
            return {str(x).strip() for x in value if str(x).strip()}

        self.disabled_destroy_ops = _name_set(c.get('DISABLED_DESTROY_OPS'))
        self.disabled_repair_ops = _name_set(c.get('DISABLED_REPAIR_OPS'))

        if self.N <= 30:
            defaults = {
                'REGRET_K': 4,
                'STATION_CAND': min(3, self.M),
                'LOCAL_SEARCH_PASSES': 2,
                'EXACT_POLISH_INTERVAL': 40,
                'EXACT_MAX_Q': 6,
                'BEAM_WIDTH': 64,
                'GLOBAL_DESTROY_PROB': 0.005,
                'ELITE_POOL_SIZE': 8,
                'MICRO_MILP_TIME_LIMIT': 2.0,
                'MICRO_MILP_GAP_CAND': 6,
            }
        elif self.N <= 80:
            defaults = {
                'REGRET_K': 3,
                'STATION_CAND': min(3, self.M),
                'LOCAL_SEARCH_PASSES': 2,
                'EXACT_POLISH_INTERVAL': 60,
                'EXACT_MAX_Q': 6,
                'BEAM_WIDTH': 24,
                'GLOBAL_DESTROY_PROB': 0.005,
                'ELITE_POOL_SIZE': 6,
                'MICRO_MILP_TIME_LIMIT': 2.0,
                'MICRO_MILP_GAP_CAND': 4,
            }
        else:
            defaults = {
                'REGRET_K': 3,
                'STATION_CAND': min(2, self.M),
                'LOCAL_SEARCH_PASSES': 1,
                'EXACT_POLISH_INTERVAL': 0,
                'EXACT_MAX_Q': 0,
                'BEAM_WIDTH': 12,
                'GLOBAL_DESTROY_PROB': 0.0,
                'ELITE_POOL_SIZE': 4,
                'MICRO_MILP_TIME_LIMIT': 0.0,
                'MICRO_MILP_GAP_CAND': 3,
            }

        self.max_iter = int(c.get('MAX_ITER', 4000))
        self.time_limit = float(c.get('TIME_LIMIT', 300.0))
        self.destroy_min = float(c.get('DESTROY_MIN', 0.12))
        self.destroy_max = float(c.get('DESTROY_MAX', 0.34))
        self.sa_T0 = float(c.get('SA_T0', 60.0))
        self.sa_alpha = float(c.get('SA_ALPHA', 0.9990))
        self.update_period = int(c.get('UPDATE_PERIOD', 20))
        self.regret_k = int(c.get('REGRET_K', defaults['REGRET_K']))
        self.station_cand = int(c.get('STATION_CAND', defaults['STATION_CAND']))
        self.local_search_passes = int(
            c.get('LOCAL_SEARCH_PASSES', defaults['LOCAL_SEARCH_PASSES'])
        )
        self.exact_polish_interval = int(
            c.get('EXACT_POLISH_INTERVAL', defaults['EXACT_POLISH_INTERVAL'])
        )
        self.exact_max_q = int(c.get('EXACT_MAX_Q', defaults['EXACT_MAX_Q']))
        self.beam_width = int(c.get('BEAM_WIDTH', defaults['BEAM_WIDTH']))
        self.global_destroy_prob = float(
            c.get('GLOBAL_DESTROY_PROB', defaults['GLOBAL_DESTROY_PROB'])
        )
        self.elite_pool_size = int(c.get('ELITE_POOL_SIZE', defaults['ELITE_POOL_SIZE']))
        self.relink_interval = int(c.get('RELINK_INTERVAL', max(25, self.update_period * 2)))
        self.restart_stagnation = int(c.get('RESTART_STAGNATION', max(75, int(1.5 * self.update_period))))
        self.recover_stagnation = int(c.get('RECOVER_STAGNATION', max(15, self.update_period // 2)))
        self.weight_min = float(c.get('WEIGHT_MIN', 0.05))
        self.rho_min = float(c.get('RHO_MIN', 0.12))
        self.rho_max = float(c.get('RHO_MAX', 0.25))
        self.micro_milp_time_limit = float(
            c.get('MICRO_MILP_TIME_LIMIT', defaults['MICRO_MILP_TIME_LIMIT'])
        )
        self.micro_milp_gap_cand = int(
            c.get('MICRO_MILP_GAP_CAND', defaults['MICRO_MILP_GAP_CAND'])
        )
        self.infeas_penalty = float(
            c.get('INFEAS_PENALTY_FOJ', self.cfg.get('INFEAS_PENALTY_FOJ', 1e7))
        )
        self.use_strict_static = True

        self.sigma_best = float(c.get('SIGMA_BEST', 12.0))
        self.sigma_improve = float(c.get('SIGMA_IMPROVE', 6.0))
        self.sigma_accept = float(c.get('SIGMA_ACCEPT', 2.0))
        self.sigma_recover = float(c.get('SIGMA_RECOVER', 4.0))
        self.objective_mode = str(c.get('OBJECTIVE_MODE', 'aligned_tail')).lower()
        self.tail_align_weight = float(
            c.get('W_TAIL_ALIGN', c.get('W_MAKESPAN', 0.05))
        )
        self.sigma_tail_improve = float(
            c.get(
                'SIGMA_TAIL_IMPROVE',
                3.0 if self.objective_mode == 'legacy_makespan_aware' else 0.0,
            )
        )
        if self.N <= 30:
            default_w_tail, default_w_bal = 0.35, 0.20
        elif self.N <= 80:
            default_w_tail, default_w_bal = 0.25, 0.12
        else:
            default_w_tail, default_w_bal = 0.12, 0.08
        if self.objective_mode == 'base_foj':
            self.search_w_tail_proxy = 0.0
            self.search_w_bal_proxy = 0.0
            self.micro_tail_lambda = 0.0
            self.longest_route_insert_penalty = 0.0
        elif self.objective_mode == 'legacy_makespan_aware':
            self.search_w_tail_proxy = float(c.get('W_TAIL_PROXY', default_w_tail))
            self.search_w_bal_proxy = float(c.get('W_BAL_PROXY', default_w_bal))
            self.micro_tail_lambda = float(c.get('LAMBDA_MICRO_TAIL', 0.30))
            self.longest_route_insert_penalty = float(
                c.get('LONGEST_ROUTE_INSERT_PENALTY', 0.15)
            )
        else:
            self.objective_mode = 'aligned_tail'
            self.search_w_tail_proxy = self.tail_align_weight
            self.search_w_bal_proxy = 0.0
            self.micro_tail_lambda = self.tail_align_weight
            self.longest_route_insert_penalty = 0.0
        self.tail_improve_eps = float(c.get('TAIL_IMPROVE_EPS', 1e-6))
        self.search_tail_boost = float(c.get('SEARCH_TAIL_BOOST', 4.0))
        self.search_late_risk_weight = float(c.get('SEARCH_LATE_RISK_WEIGHT', 0.03))
        self.enable_no_return_repair = bool(c.get('NO_RETURN_REPAIR', True))
        self.enable_repair_fallback = bool(c.get('ENABLE_REPAIR_FALLBACK', True))
        self.light_ls_main = bool(c.get('LIGHT_LS_MAIN', True))
        self.full_ls_interval = int(c.get('FULL_LS_INTERVAL', 50))
        self.allow_full_local_search = bool(
            c.get('ALLOW_FULL_LOCAL_SEARCH', not self.xlarge_fast_mode)
        )
        self.enable_final_polish = bool(
            c.get('ENABLE_FINAL_POLISH', not self.xlarge_fast_mode)
        )
        self.prep_time_frac = float(c.get('PREP_TIME_FRAC', 0.08))
        self.polish_time_frac = float(c.get('POLISH_TIME_FRAC', 0.17))
        self.light_local_search_passes = int(c.get('LIGHT_LOCAL_SEARCH_PASSES', 1))
        self.light_ls_trials = int(c.get('LIGHT_LS_TRIALS', 80 if self.N <= 30 else 60))
        self.controlled_split_min = int(c.get('CONTROLLED_SPLIT_MIN', 4))
        self.controlled_split_max = int(c.get('CONTROLLED_SPLIT_MAX', 6))
        self.operator_warmup_trials = int(c.get('OPERATOR_WARMUP_TRIALS', 0))
        self.xlarge_insert_gap_cand = int(c.get('XLARGE_INSERT_GAP_CAND', 18))
        self.xlarge_random_insert_gap_cand = int(
            c.get('XLARGE_RANDOM_INSERT_GAP_CAND', 24)
        )
        self.xlarge_seed_insert_gap_cand = int(
            c.get('XLARGE_SEED_INSERT_GAP_CAND', self.xlarge_insert_gap_cand)
        )
        self.xlarge_seed_route_gap_cand = int(c.get('XLARGE_SEED_ROUTE_GAP_CAND', 12))
        self.xlarge_max_seqs_per_gap = int(c.get('XLARGE_MAX_SEQS_PER_GAP', 5))
        self.xlarge_destroy_q_max = int(c.get('XLARGE_DESTROY_Q_MAX', 12))
        self.xlarge_regret_scan_cap = int(c.get('XLARGE_REGRET_SCAN_CAP', 6))
        self.xlarge_iteration_slack_sec = float(c.get('XLARGE_ITERATION_SLACK_SEC', 8.0))
        self.xlarge_repair_exact_eval = bool(c.get('XLARGE_REPAIR_EXACT_EVAL', False))
        self.xlarge_repair_exact_top_k = int(c.get('XLARGE_REPAIR_EXACT_TOP_K', 6))

        self.seed_pool_size = int(c.get('SEED_POOL_SIZE', 5))
        self.seed_pool: List[List[List[int]]] = []
        self.seed_used_idx = 0

        self.lahc_length = int(c.get('LAHC_LENGTH', 50 if self.N <= 30 else 80))
        self.lahc_buffer: deque = deque(maxlen=self.lahc_length)
        self.use_lahc = bool(c.get('USE_LAHC', True))
        self.rrt_deviation = float(c.get('RRT_DEVIATION', 0.005))

        self.soft_restart_stagnation = int(c.get('SOFT_RESTART_STAG', 60))
        self.mid_restart_stagnation = int(c.get('MID_RESTART_STAG', 150))
        self.hard_restart_stagnation = int(c.get('HARD_RESTART_STAG', 300))
        self.hamming_threshold = int(
            c.get('HAMMING_THRESHOLD', 2 if self.N <= 30 else max(2, self.N // 4))
        )
        self.large_pulse_period = int(c.get('LARGE_PULSE_PERIOD', 100))
        self.large_pulse_frac = float(c.get('LARGE_PULSE_FRAC', 0.55))
        self.weight_window = int(c.get('WEIGHT_WINDOW', 30))
        self.restart_counts = {'soft': 0, 'mid': 0, 'hard': 0}

        self.domain_destroy_ops = [
            ('line_temporal_shaw', self._destroy_line_temporal_shaw),
            ('energy_charge_block', self._destroy_energy_charge_block),
            ('critical_tw_bottleneck', self._destroy_critical_tw_bottleneck),
            ('slack_critical_block', self._destroy_slack_critical_block),
            # ('pareto_workload', self._destroy_pareto_workload),
            ('tail_path_aware', self._destroy_tail_path_aware),
            ('station_path_saving', self._destroy_station_path_saving),
            ('large_pulse', self._destroy_large_pulse),
            ('random_route', self._destroy_random_route),
            # ('makespan_balance', self._destroy_makespan_balance),
            # ('controlled_split', self._destroy_controlled_split),
        ]
        self.domain_repair_ops = [
            ('resource_regret_k', self._repair_resource_regret),
            ('regret_balanced', self._repair_regret_balanced),
            ('corridor_block', self._repair_corridor_block),
            ('micro_milp_fragment', self._repair_micro_milp_fragment),
            ('station_aware_greedy', self._repair_station_aware_greedy),
        ]
        self.legacy_destroy_ops = [
            ('random', self._destroy_random),
            ('worst', self._destroy_worst),
            ('related', self._destroy_related),
        ]
        self.legacy_repair_ops = [
            ('greedy', self._repair_greedy),
            ('regret2', self._repair_regret2),
        ]
        self.xlarge_destroy_ops = [
            ('random_removal', self._destroy_random),
            ('worst_removal', self._destroy_worst),
            ('shaw_related_removal', self._destroy_related),
            ('tail_route_block', self._destroy_tail_critical_removal),
            ('station_energy_block', self._destroy_station_energy_block),
        ]
        self.xlarge_repair_ops = [
            ('greedy_insertion', self._repair_xlarge_greedy),
            ('regret2_insertion', self._repair_xlarge_regret2),
            ('resource_regret_k', self._repair_xlarge_resource_regret),
            ('station_aware_greedy', self._repair_xlarge_station_aware_greedy),
            ('random_insertion', self._repair_xlarge_random_insertion),
        ]
        operator_profile = str(c.get('OPERATOR_PROFILE', 'domain')).lower()
        destroy_profile = str(c.get('DESTROY_PROFILE', operator_profile)).lower()
        repair_profile = str(c.get('REPAIR_PROFILE', operator_profile)).lower()
        if operator_profile == 'mixed':
            destroy_profile = str(c.get('DESTROY_PROFILE', 'domain')).lower()
            repair_profile = str(c.get('REPAIR_PROFILE', 'legacy')).lower()

        if destroy_profile == 'legacy':
            self.destroy_profile = 'legacy'
        elif destroy_profile == 'xlarge_hybrid':
            self.destroy_profile = 'xlarge_hybrid'
        else:
            self.destroy_profile = 'domain'
        if repair_profile == 'legacy':
            self.repair_profile = 'legacy'
        elif repair_profile == 'xlarge_hybrid':
            self.repair_profile = 'xlarge_hybrid'
        else:
            self.repair_profile = 'domain'
        self.operator_profile = operator_profile
        if self.destroy_profile == 'legacy':
            self.destroy_ops = list(self.legacy_destroy_ops)
        elif self.destroy_profile == 'xlarge_hybrid':
            self.destroy_ops = list(self.xlarge_destroy_ops)
        else:
            self.destroy_ops = list(self.domain_destroy_ops)
        if self.repair_profile == 'legacy':
            self.repair_ops = list(self.legacy_repair_ops)
        elif self.repair_profile == 'xlarge_hybrid':
            self.repair_ops = list(self.xlarge_repair_ops)
        else:
            self.repair_ops = list(self.domain_repair_ops)
        if self.disabled_destroy_ops:
            self.destroy_ops = [
                item for item in self.destroy_ops
                if item[0] not in self.disabled_destroy_ops
            ]
            if not self.destroy_ops:
                raise ValueError(
                    'DISABLED_DESTROY_OPS removed every destroy operator'
                )
        if self.disabled_repair_ops:
            self.repair_ops = [
                item for item in self.repair_ops
                if item[0] not in self.disabled_repair_ops
            ]
            if not self.repair_ops:
                raise ValueError(
                    'DISABLED_REPAIR_OPS removed every repair operator'
                )
        self.d_weights = np.ones(len(self.destroy_ops), dtype=np.float64)
        self.r_weights = np.ones(len(self.repair_ops), dtype=np.float64)
        for idx, (name, _) in enumerate(self.destroy_ops):
            if name in {'controlled_split', 'large_pulse'}:
                self.d_weights[idx] = 0.25
            elif name in {'random_route', 'energy_charge_block', 'slack_critical_block'}:
                self.d_weights[idx] = 0.50
            elif name in {'tail_route_block', 'station_energy_block'}:
                self.d_weights[idx] = 0.80
        for idx, (name, _) in enumerate(self.repair_ops):
            if name in {'station_aware_greedy', 'corridor_block'}:
                self.r_weights[idx] = 0.50
            elif name == 'random_insertion':
                self.r_weights[idx] = 0.35
        self.d_score_history: List[deque] = [
            deque(maxlen=self.weight_window) for _ in range(len(self.destroy_ops))
        ]
        self.r_score_history: List[deque] = [
            deque(maxlen=self.weight_window) for _ in range(len(self.repair_ops))
        ]
        self.d_total_count = np.zeros(len(self.destroy_ops), dtype=np.int64)
        self.r_total_count = np.zeros(len(self.repair_ops), dtype=np.int64)

        self._rng = random.Random(seed)
        np.random.seed(seed)

        self.T: Dict[tuple, Tuple[float, float]] = {}
        self.static_reachable_tasks: Optional[set] = None
        self.history: List[Tuple[int, float, float]] = []
        self.trace: List[Dict] = []
        self.elite_pool: List[Dict] = []
        self.seed_diagnostics: List[Dict] = []
        self.selected_seed_name = ''
        self._active_work_deadline: Optional[float] = None
        self._active_repair_context: Optional[Dict] = None
        self._last_relink_it = -10**9
        self._last_restart_it = -10**9
        self._last_soft_restart_it = -10**9
        self._last_mid_restart_it = -10**9
        self._last_hard_restart_it = -10**9

    # =========================================================================
    # 主入口
    # =========================================================================

    def solve(self, verbose: bool = True) -> Dict:
        t_start = time.time()
        self.T = precompute_cost_matrix(self.env)
        self.static_reachable_tasks = self._compute_static_reachable_tasks()

        prep_budget = max(0.0, self.time_limit * self.prep_time_frac)
        polish_budget = max(0.0, self.time_limit * self.polish_time_frac)
        final_deadline = t_start + self.time_limit
        main_deadline = max(t_start, final_deadline - polish_budget)

        if verbose:
            print(
                f'  [ALNS-V11-V7] budget: prep={prep_budget:.1f}s  '
                f'main={max(0.0, main_deadline - (t_start + prep_budget)):.1f}s  '
                f'polish={polish_budget:.1f}s  total={self.time_limit:.1f}s'
            )

        sol, cost, cost_bd = self._build_seed_pool_and_select_best(
            verbose=verbose,
            prep_deadline=t_start + prep_budget,
        )
        best_sol = deepcopy(sol)
        best_cost = cost
        best_bd = dict(cost_bd)
        last_improve_it = 0
        self._update_elite_pool(best_sol, best_cost, force=True)
        self._reset_lahc_buffer(cost, inflate=1.0)

        if verbose:
            print(
                f'  [ALNS-V11-V7] init best={best_cost:.2f}  '
                f'seeds={len(self.seed_pool)}  elite={len(self.elite_pool)}'
            )

        n_iters = 0

        for it in range(self.max_iter):
            now = time.time()
            min_iter_slack = self.xlarge_iteration_slack_sec if self.xlarge_fast_mode else 0.5
            if now >= main_deadline - min_iter_slack:
                break
            n_iters = it + 1
            stagnation = max(0, it - last_improve_it)

            if (
                stagnation >= self.hard_restart_stagnation
                and (it - self._last_hard_restart_it) >= self.hard_restart_stagnation
            ):
                sol, cost, cost_bd = self._hard_restart()
                self._last_hard_restart_it = it
                self.restart_counts['hard'] += 1
                self._reset_lahc_buffer(cost)
                stagnation = 0
            elif (
                stagnation >= self.mid_restart_stagnation
                and (it - self._last_mid_restart_it) >= self.mid_restart_stagnation
            ):
                sol, cost, cost_bd = self._mid_restart(sol, cost, best_sol, best_cost)
                self._last_mid_restart_it = it
                self.restart_counts['mid'] += 1
                self._reset_lahc_buffer(cost)
                stagnation = max(0, it - last_improve_it)
            elif (
                stagnation >= self.soft_restart_stagnation
                and (it - self._last_soft_restart_it) >= self.soft_restart_stagnation
            ):
                self._soft_restart(best_cost)
                self._last_soft_restart_it = it
                self.restart_counts['soft'] += 1

            if cost < best_cost - 1e-9:
                best_sol = deepcopy(sol)
                best_cost = cost
                best_bd = dict(cost_bd)
                last_improve_it = it
                self._update_elite_pool(best_sol, best_cost)

            d_idx = self._select_destroy_operator(cost_bd, stagnation)
            r_idx = self._select_repair_operator(cost_bd, stagnation)
            q = self._adaptive_destroy_size(it, last_improve_it)
            if (
                it > 0
                and self.large_pulse_period > 0
                and it % self.large_pulse_period == 0
                and stagnation > self.update_period
            ):
                pulse_idx = self._find_destroy_idx_by_name('large_pulse')
                if pulse_idx is not None:
                    d_idx = pulse_idx
                    q = max(q, int(self.large_pulse_frac * self.N))

            before_bd = dict(cost_bd)
            pre_move_sig = self._route_signature(sol)
            destroy_name = self.destroy_ops[d_idx][0]
            repair_name = self.repair_ops[r_idx][0]
            self._active_work_deadline = main_deadline - 0.5
            partial_sol, removed = self.destroy_ops[d_idx][1](sol, q)
            if self._work_time_low(1.5):
                self._active_work_deadline = None
                break
            self._active_repair_context = self._make_repair_context(
                destroy_name,
                sol,
                removed,
            )
            _, destroy_bd = self._evaluate(
                partial_sol, strict=True, return_breakdown=True
            )

            try:
                repaired_sol = self.repair_ops[r_idx][1](partial_sol, removed)
                repaired_sol = self._clean_redundant_stations(repaired_sol)
                repair_cost, repair_bd = self._evaluate(
                    repaired_sol, strict=True, return_breakdown=True
                )

                if (
                    self.enable_repair_fallback
                    and
                    self._active_repair_context
                    and self._route_signature(repaired_sol) == pre_move_sig
                    and repair_name != 'regret_balanced'
                ):
                    alt_repaired = self._repair_regret_balanced(partial_sol, removed)
                    alt_repaired = self._clean_redundant_stations(alt_repaired)
                    alt_cost, alt_bd = self._evaluate(
                        alt_repaired, strict=True, return_breakdown=True
                    )
                    if (
                        alt_cost < repair_cost - 1e-9
                        or self._route_signature(alt_repaired) != pre_move_sig
                    ):
                        repaired_sol = alt_repaired
                        repair_cost = alt_cost
                        repair_bd = alt_bd
            finally:
                self._active_repair_context = None

            new_sol = repaired_sol
            new_cost = repair_cost
            new_bd = repair_bd

            if self.local_search_passes > 0:
                main_time_left = main_deadline - time.time()
                run_full_ls = (
                    self.allow_full_local_search
                    and
                    main_time_left > 5.0
                    and (
                        not self.light_ls_main
                        or (
                            self.full_ls_interval > 0
                            and (it + 1) % self.full_ls_interval == 0
                        )
                        or stagnation >= self.update_period * 2
                    )
                )
                repair_changed = self._route_signature(new_sol) != pre_move_sig
                if run_full_ls:
                    new_sol = self._local_search(new_sol, max_passes=self.local_search_passes)
                elif repair_changed and main_time_left > 0.5:
                    new_sol = self._local_search_light(
                        new_sol,
                        max_passes=max(1, self.light_local_search_passes),
                    )
                    new_cost, new_bd = self._evaluate(
                        new_sol, strict=True, return_breakdown=True
                    )
                    if self.allow_full_local_search and new_cost < best_cost - 1e-9:
                        new_sol = self._local_search(
                            new_sol,
                            max_passes=self.local_search_passes,
                        )
                new_cost, new_bd = self._evaluate(new_sol, strict=True, return_breakdown=True)

            if (
                self.exact_max_q > 0
                and self.exact_polish_interval > 0
                and (it + 1) % self.exact_polish_interval == 0
                and time.time() < main_deadline - 3.0
            ):
                polished = self._exact_polish(new_sol, q_max=self.exact_max_q)
                polished_cost, polished_bd = self._evaluate(
                    polished, strict=True, return_breakdown=True
                )
                if polished_cost < new_cost - 1e-9:
                    new_sol = polished
                    new_cost = polished_cost
                    new_bd = polished_bd

            score = 0.0
            temperature = self._temperature_at(it)
            recovered = (not bool(cost_bd.get('foj_feasible', True))) and bool(new_bd.get('foj_feasible', False))
            tail_improved = (
                float(new_bd.get('tail_proxy', 0.0))
                < float(before_bd.get('tail_proxy', 0.0)) - self.tail_improve_eps
            )
            accepted = False
            improved_best = False
            candidate_changed = self._route_signature(new_sol) != pre_move_sig
            if new_cost < best_cost - 1e-9:
                best_sol = deepcopy(new_sol)
                best_cost = new_cost
                best_bd = dict(new_bd)
                sol = new_sol
                cost = new_cost
                cost_bd = new_bd
                last_improve_it = it
                score = self.sigma_best
                self._update_elite_pool(best_sol, best_cost)
                accepted = True
                improved_best = True
            elif new_cost < cost - 1e-9:
                sol = new_sol
                cost = new_cost
                cost_bd = new_bd
                score = self.sigma_improve
                self._update_elite_pool(sol, cost)
                accepted = True
            else:
                if self._lahc_accept(new_cost, cost):
                    sol = new_sol
                    cost = new_cost
                    cost_bd = new_bd
                    score = self.sigma_accept
                    self._update_elite_pool(sol, cost)
                    accepted = True
                else:
                    delta = new_cost - cost
                    if self._rng.random() < math.exp(-delta / max(temperature, 1e-6)):
                        sol = new_sol
                        cost = new_cost
                        cost_bd = new_bd
                        score = self.sigma_accept * 0.5
                        self._update_elite_pool(sol, cost)
                        accepted = True

            self._lahc_update(cost)

            if recovered:
                score += self.sigma_recover
            if accepted and tail_improved:
                score += self.sigma_tail_improve
            if accepted and not candidate_changed and score <= self.sigma_accept + 1e-9:
                score = 0.0

            self.d_score_history[d_idx].append(float(score))
            self.r_score_history[r_idx].append(float(score))
            self.d_total_count[d_idx] += 1
            self.r_total_count[r_idx] += 1

            if (it + 1) % self.update_period == 0:
                self._update_weights(stagnation=max(0, it - last_improve_it))

            self.history.append((it, cost, best_cost))
            self.trace.append(
                self._build_trace_entry(
                    it=it,
                    destroy_name=destroy_name,
                    repair_name=repair_name,
                    q=q,
                    before_bd=before_bd,
                    destroy_bd=destroy_bd,
                    repair_bd=repair_bd,
                    after_bd=new_bd,
                    accepted=accepted,
                    improved_best=improved_best,
                    elapsed_sec=time.time() - t_start,
                    score=score,
                    temperature=temperature,
                    stagnation=max(0, it - last_improve_it),
                    current_cost_after=cost,
                    best_cost_after=best_cost,
                    destroy_weight=float(self.d_weights[d_idx]),
                    repair_weight=float(self.r_weights[r_idx]),
                )
            )

            if verbose and (it + 1) % max(self.max_iter // 10, 1) == 0:
                elapsed = time.time() - t_start
                print(
                    f'  [ALNS-V11-V7] iter {it+1:5d}  cur={cost:10.2f}  best={best_cost:10.2f}  '
                    f't={elapsed:6.1f}s  stag={stagnation:3d}  d_w={np.round(self.d_weights, 2)}  '
                    f'r_w={np.round(self.r_weights, 2)}'
                )
            self._active_work_deadline = None

        self._active_work_deadline = None

        polish_deadline = max(time.time(), final_deadline - 0.5)
        polish_iter = 0
        if verbose:
            print(f'  [ALNS-V11-V7] polish phase starts at t={time.time() - t_start:.1f}s')
        while self.enable_final_polish and time.time() < polish_deadline and polish_iter < 10:
            polish_iter += 1
            improved_in_pass = False

            if self.allow_full_local_search and time.time() < polish_deadline - 0.3:
                polished = self._local_search(best_sol, max_passes=2)
                polished_cost, polished_bd = self._evaluate(
                    polished, strict=True, return_breakdown=True
                )
                if polished_cost < best_cost - 1e-9:
                    best_sol = polished
                    best_cost = polished_cost
                    best_bd = dict(polished_bd)
                    self._update_elite_pool(best_sol, best_cost)
                    improved_in_pass = True

            elif time.time() < polish_deadline - 0.3:
                polished = self._local_search_light(best_sol, max_passes=1)
                polished_cost, polished_bd = self._evaluate(
                    polished, strict=True, return_breakdown=True
                )
                if polished_cost < best_cost - 1e-9:
                    best_sol = polished
                    best_cost = polished_cost
                    best_bd = dict(polished_bd)
                    self._update_elite_pool(best_sol, best_cost)
                    improved_in_pass = True

            if self.exact_max_q > 0 and time.time() < polish_deadline - 3.0:
                exact = self._exact_polish(best_sol, q_max=self.exact_max_q)
                exact_cost, exact_bd = self._evaluate(
                    exact, strict=True, return_breakdown=True
                )
                if exact_cost < best_cost - 1e-9:
                    best_sol = exact
                    best_cost = exact_cost
                    best_bd = dict(exact_bd)
                    self._update_elite_pool(best_sol, best_cost)
                    improved_in_pass = True

            if not improved_in_pass:
                break

        elapsed = time.time() - t_start
        if verbose:
            print(f'  [ALNS-V11-V7] final replay through LowerSolver, total t={elapsed:.1f}s')

        if bool(self.cfg.get('FORCE_COMPLETE', False)):
            best_sol = self._force_complete_routes(best_sol)
            best_cost, best_bd = self._evaluate(best_sol, strict=True, return_breakdown=True)

        static_soft = self._evaluate(best_sol, strict=False)
        static_feasible, static_breakdown = self._foj_feasible(
            best_sol, return_breakdown=True
        )
        result = execute_routes_in_env(
            self.env,
            best_sol,
        )
        result['routes'] = best_sol
        result['alns_iters'] = n_iters
        result['alns_best_cost'] = float(best_cost)
        result['alns_best_search_cost'] = float(best_cost)
        result['alns_best_breakdown'] = best_bd
        result['alns_runtime'] = float(elapsed)
        result['alns_history'] = self.history
        result['alns_trace_summary'] = self.trace
        result['alns_static_soft'] = float(static_soft)
        result['alns_static_feasible'] = float(static_feasible)
        result['alns_static_aligned'] = float(static_breakdown.get('foj_aligned', static_feasible))
        result['alns_static_breakdown'] = static_breakdown
        result['alns_best_tail_proxy'] = float(best_bd.get('tail_proxy', 0.0))
        result['alns_best_imbalance_proxy'] = float(best_bd.get('route_time_std_proxy', 0.0))
        result['alns_elite_size'] = len(self.elite_pool)
        result['alns_operator_profile'] = self.operator_profile
        result['alns_destroy_profile'] = self.destroy_profile
        result['alns_repair_profile'] = self.repair_profile
        result['alns_disabled_destroy_ops'] = ','.join(sorted(self.disabled_destroy_ops))
        result['alns_disabled_repair_ops'] = ','.join(sorted(self.disabled_repair_ops))
        result['alns_objective_mode'] = self.objective_mode
        result['alns_enable_repair_fallback'] = bool(self.enable_repair_fallback)
        result['alns_tail_align_weight'] = self.tail_align_weight
        result['alns_search_tail_boost'] = float(self.search_tail_boost)
        result['alns_search_tail_weight'] = float(
            self.tail_align_weight * self.search_tail_boost
            if self.objective_mode == 'aligned_tail'
            else self.search_w_tail_proxy
        )
        result['alns_version'] = 'V11-V7'
        result['alns_seed_pool_size'] = len(self.seed_pool)
        result['alns_lahc_length'] = self.lahc_length
        result['alns_restart_counts'] = dict(self.restart_counts)
        result['alns_operator_stats'] = self._build_operator_stats()
        result['alns_selected_seed'] = self.selected_seed_name
        result['alns_seed_diagnostics'] = list(self.seed_diagnostics)
        result['alns_seed_build_seconds'] = float(
            sum(float(item.get('build_seconds', 0.0)) for item in self.seed_diagnostics)
        )
        result['alns_selected_seed_diagnostic'] = next(
            (
                dict(item)
                for item in self.seed_diagnostics
                if str(item.get('seed_name')) == self.selected_seed_name.replace('+light_ls', '')
            ),
            {},
        )
        result['alns_xlarge_fast_mode'] = bool(self.xlarge_fast_mode)
        result['alns_allow_full_local_search'] = bool(self.allow_full_local_search)
        result['alns_enable_final_polish'] = bool(self.enable_final_polish)
        result['alns_effective_iter_per_sec'] = float(n_iters / max(elapsed, 1e-9))
        return result

    # =========================================================================
    # 评价
    # =========================================================================

    def _evaluate(
        self,
        routes: List[List[int]],
        strict: Optional[bool] = None,
        return_breakdown: bool = False,
    ):
        if strict is None:
            strict = self.use_strict_static
        if not bool(strict):
            return quick_evaluate_routes(
                self.env,
                routes,
                self.T,
                strict=False,
                return_breakdown=return_breakdown,
            )

        base_cost, breakdown = quick_evaluate_routes(
            self.env,
            routes,
            self.T,
            strict=True,
            return_breakdown=True,
        )
        if self.objective_mode == 'aligned_tail':
            feasible_base = float(
                breakdown.get(
                    'foj_feasible_base',
                    breakdown.get('foj_feasible_cost', base_cost),
                )
            )
            makespan = float(
                breakdown.get(
                    'foj_makespan',
                    breakdown.get(
                        'max_route_time_proxy',
                        breakdown.get('tail_proxy', 0.0),
                    ),
                )
            )
            search_tail_weight = self.tail_align_weight * self.search_tail_boost
            search_tail_penalty = search_tail_weight * makespan
            search_cost = feasible_base + search_tail_penalty
            breakdown['search_tail_penalty'] = float(search_tail_penalty)
            breakdown['search_tail_weight'] = float(search_tail_weight)
            breakdown['search_balance_penalty'] = 0.0
        else:
            search_cost = self._search_cost_from_breakdown(breakdown)
            breakdown['search_tail_penalty'] = (
                self.search_w_tail_proxy * float(breakdown.get('tail_proxy', 0.0))
            )
            breakdown['search_tail_weight'] = float(self.search_w_tail_proxy)
            breakdown['search_balance_penalty'] = (
                self.search_w_bal_proxy * float(breakdown.get('route_time_std_proxy', 0.0))
            )
        breakdown['search_cost'] = float(search_cost)
        if return_breakdown:
            return float(search_cost), breakdown
        return float(search_cost)

    def _foj_feasible(
        self,
        routes: List[List[int]],
        return_breakdown: bool = False,
    ):
        return quick_evaluate_routes(
            self.env,
            routes,
            self.T,
            strict=True,
            return_breakdown=return_breakdown,
        )

    def _work_time_left(self) -> float:
        if self._active_work_deadline is None:
            return float('inf')
        return float(self._active_work_deadline - time.time())

    def _work_time_low(self, min_left: float = 0.5) -> bool:
        return self.xlarge_fast_mode and self._work_time_left() <= float(min_left)

    def _search_cost_from_breakdown(self, breakdown: Dict) -> float:
        base_cost = float(
            breakdown.get('foj_feasible_base', breakdown.get('foj_feasible_cost', breakdown.get('foj', float('inf'))))
        )
        if self.objective_mode == 'base_foj':
            return base_cost
        if self.objective_mode == 'aligned_tail':
            return float(breakdown.get('foj_aligned', base_cost))
        tail_proxy = float(breakdown.get('tail_proxy', 0.0))
        balance_proxy = float(breakdown.get('route_time_std_proxy', 0.0))
        return (
            base_cost
            + self.search_w_tail_proxy * tail_proxy
            + self.search_w_bal_proxy * balance_proxy
        )

    # =========================================================================
    # 初始解
    # =========================================================================

    def _build_initial_solution(self) -> List[List[int]]:
        return self._build_initial_solution_v6()

    def _build_seed_pool_and_select_best(
        self,
        verbose: bool,
        prep_deadline: float,
    ) -> Tuple[List[List[int]], float, Dict]:
        constructors = self._seed_constructors()[: max(1, self.seed_pool_size)]
        self.seed_diagnostics = []

        candidates = []
        for name, ctor in constructors:
            if (
                not self.xlarge_fast_mode
                and time.time() > prep_deadline
                and candidates
            ):
                break
            seed_t0 = time.time()
            try:
                seed_sol = self._clean_redundant_stations(ctor())
                if self.local_search_passes > 0 and not self.xlarge_fast_mode:
                    seed_sol = self._local_search(seed_sol, max_passes=1)
                    seed_sol = self._clean_redundant_stations(seed_sol)
                seed_cost, seed_bd = self._evaluate(
                    seed_sol, strict=True, return_breakdown=True
                )
                diag = self._build_seed_diagnostic(
                    name=name,
                    routes=seed_sol,
                    cost=seed_cost,
                    breakdown=seed_bd,
                    build_seconds=time.time() - seed_t0,
                    status='ok',
                )
                self.seed_diagnostics.append(diag)
                candidate = {
                    'cost': float(seed_cost),
                    'routes': seed_sol,
                    'breakdown': seed_bd,
                    'name': name,
                    'diagnostic': diag,
                }
                candidates.append(candidate)
                self.seed_pool.append(deepcopy(seed_sol))
                self._update_elite_pool(seed_sol, seed_cost, force=True)
                if verbose:
                    print(
                        f'  [ALNS-V11-V7] {name:22s} '
                        f'cost={seed_cost:10.2f} planned={diag["planned_tasks"]:3d}/{self.N} '
                        f'feasible={diag["foj_feasible"]}'
                    )
            except Exception as exc:
                self.seed_diagnostics.append({
                    'seed_name': name,
                    'status': 'failed',
                    'error': repr(exc),
                    'build_seconds': float(time.time() - seed_t0),
                })
                if verbose:
                    print(f'  [ALNS-V11-V7] {name} failed: {exc!r}')

        if not candidates:
            sol = self._clean_redundant_stations(self._build_initial_solution_v6())
            cost, bd = self._evaluate(sol, strict=True, return_breakdown=True)
            self.seed_pool.append(deepcopy(sol))
            self._update_elite_pool(sol, cost, force=True)
            self.selected_seed_name = 'fallback_initial_v6'
            return sol, cost, bd

        candidates.sort(key=self._seed_selection_key)
        best = candidates[0]
        best_cost = float(best['cost'])
        best_sol = best['routes']
        best_bd = best['breakdown']
        best_name = str(best['name'])
        if (
            self.xlarge_fast_mode
            and self.local_search_passes > 0
            and self._seed_is_complete_feasible(best['diagnostic'])
        ):
            polished = self._local_search_light(best_sol, max_passes=1)
            polished = self._clean_redundant_stations(polished)
            polished_cost, polished_bd = self._evaluate(
                polished, strict=True, return_breakdown=True
            )
            if polished_cost < best_cost - 1e-9:
                best_sol = polished
                best_cost = float(polished_cost)
                best_bd = polished_bd
                best_name = f'{best_name}+light_ls'
                self._update_elite_pool(best_sol, best_cost, force=True)
        if verbose:
            print(f'  [ALNS-V11-V7] selected {best_name} as start')
        self.selected_seed_name = best_name
        return best_sol, best_cost, best_bd

    def _seed_constructors(self):
        if self.xlarge_fast_mode:
            return [
                ('seed_priority_urgency', self._seed_priority_urgency),
                ('seed_traditional_cheapest', self._seed_traditional_cheapest_earliest_deadline),
                ('seed_spatial_cluster', self._seed_spatial_cluster),
                ('seed_line_partition', self._seed_line_partition),
                ('seed_tw_path_force_complete', self._seed_tw_path_force_complete),
            ]
        return [
            ('seed_tw_finish', self._seed_tw_l_earliest_finish),
            ('seed_tw_path', self._seed_tw_l_min_detour),
            ('seed_spatial_cluster', self._seed_spatial_cluster),
            ('seed_line_partition', self._seed_line_partition),
            ('seed_priority_urgency', self._seed_priority_urgency),
        ]

    def _planned_task_count(self, routes: List[List[int]]) -> int:
        return len({
            int(action)
            for route in routes
            for action in route
            if 0 <= int(action) < self.N
        })

    def _build_seed_diagnostic(
        self,
        name: str,
        routes: List[List[int]],
        cost: float,
        breakdown: Dict,
        build_seconds: float,
        status: str,
    ) -> Dict:
        planned = self._planned_task_count(routes)
        return {
            'seed_name': str(name),
            'status': str(status),
            'build_seconds': float(build_seconds),
            'planned_tasks': int(planned),
            'tasks_total': int(self.N),
            'complete': bool(planned == self.N and int(breakdown.get('foj_unfinished', 0)) == 0),
            'foj_feasible': bool(breakdown.get('foj_feasible', False)),
            'search_cost': float(cost),
            'foj_aligned': float(breakdown.get('foj_aligned', cost)),
            'foj_feasible_base': float(breakdown.get('foj_feasible_base', cost)),
            'foj_path_cost': float(breakdown.get('foj_path_cost', 0.0)),
            'foj_tw_penalty': float(breakdown.get('foj_tw_penalty', 0.0)),
            'foj_tail_penalty': float(breakdown.get('foj_tail_penalty', 0.0)),
            'foj_energy_penalty': float(breakdown.get('foj_energy_penalty', 0.0)),
            'foj_unreachable_penalty': float(breakdown.get('foj_unreachable_penalty', 0.0)),
            'foj_revisit_penalty': float(breakdown.get('foj_revisit_penalty', 0.0)),
            'foj_horizon_penalty': float(breakdown.get('foj_horizon_penalty', 0.0)),
            'makespan_proxy': float(breakdown.get('foj_makespan', 0.0)),
            'route_time_std_proxy': float(breakdown.get('route_time_std_proxy', 0.0)),
            'station_visits': int(
                sum(1 for route in routes for action in route if self.N <= int(action) < self.N + self.M)
            ),
            'route_task_counts': self._route_task_counts(routes),
        }

    def _seed_is_complete_feasible(self, diagnostic: Dict) -> bool:
        return bool(diagnostic.get('complete')) and bool(diagnostic.get('foj_feasible'))

    def _seed_selection_key(self, candidate: Dict) -> Tuple:
        diag = candidate.get('diagnostic', {})
        complete = bool(diag.get('complete'))
        feasible = bool(diag.get('foj_feasible'))
        if complete and feasible:
            feasibility_rank = 0
        elif complete:
            feasibility_rank = 1
        else:
            feasibility_rank = 2
        return (
            feasibility_rank,
            float(candidate.get('cost', float('inf'))),
            float(diag.get('foj_path_cost', float('inf'))),
            float(diag.get('foj_tw_penalty', float('inf'))),
            float(diag.get('route_time_std_proxy', float('inf'))),
        )

    def _seed_tw_l_earliest_finish(self) -> List[List[int]]:
        return self._build_initial_solution_v6()

    def _build_initial_solution_v6(self) -> List[List[int]]:
        task_order = sorted(
            self._filter_reachable_tids(range(self.N)),
            key=lambda i: float(self.env.tasks_info[i, 7]),
        )

        routes: List[List[int]] = [[] for _ in range(self.K)]
        uav_finish_t = [0.0] * self.K
        uav_loc_type = ['uav'] * self.K
        uav_loc_idx = list(range(self.K))
        uav_battery = [float(self.env.uav_battery[k]) for k in range(self.K)]

        max_battery = float(self.cfg['MAX_BATTERY'])
        charge_rate = float(self.cfg.get('CHARGE_RATE', 1.0))
        p_hov = float(self.cfg.get('P_HOV', 0.0))
        charge_dwell = 0.5 * max_battery / max(charge_rate, 1e-6)

        for task_idx in task_order:
            best_k = -1
            best_finish = float('inf')
            best_via_station = -1

            for k in range(self.K):
                key1 = (uav_loc_type[k], uav_loc_idx[k], 'task_entry', task_idx)
                key2 = ('task_entry', task_idx, 'task_exit', task_idx)
                if key1 in self.T and key2 in self.T:
                    ft1, e1 = self.T[key1]
                    ft2, e2 = self.T[key2]
                    if np.isfinite(ft1) and np.isfinite(ft2):
                        srv = float(self.env.tasks_info[task_idx, 6])
                        e_total = float(e1) + float(e2) + srv * p_hov
                        if uav_battery[k] >= e_total - 1e-6:
                            finish = uav_finish_t[k] + float(ft1) + float(ft2) + srv
                            if finish < best_finish:
                                best_finish = finish
                                best_k = k
                                best_via_station = -1

                for station_idx in range(self.M):
                    key_sta = (uav_loc_type[k], uav_loc_idx[k], 'station', station_idx)
                    key_from = ('station', station_idx, 'task_entry', task_idx)
                    if key_sta not in self.T or key_from not in self.T or key2 not in self.T:
                        continue
                    ft_sta, e_sta = self.T[key_sta]
                    ft_from, e_from = self.T[key_from]
                    ft2, e2 = self.T[key2]
                    if not np.isfinite(ft_sta) or not np.isfinite(ft_from) or not np.isfinite(ft2):
                        continue
                    if uav_battery[k] < float(e_sta) - 1e-6:
                        continue
                    srv = float(self.env.tasks_info[task_idx, 6])
                    e_after_charge = float(e_from) + float(e2) + srv * p_hov
                    if max_battery < e_after_charge - 1e-6:
                        continue
                    finish = (
                        uav_finish_t[k]
                        + float(ft_sta)
                        + charge_dwell
                        + float(ft_from)
                        + float(ft2)
                        + srv
                    )
                    if finish < best_finish:
                        best_finish = finish
                        best_k = k
                        best_via_station = station_idx

            if best_k >= 0:
                k = best_k
                if best_via_station >= 0:
                    station_idx = best_via_station
                    key_sta = (uav_loc_type[k], uav_loc_idx[k], 'station', station_idx)
                    ft_sta, _ = self.T[key_sta]
                    routes[k].append(self.N + station_idx)
                    uav_battery[k] = max_battery
                    uav_loc_type[k] = 'station'
                    uav_loc_idx[k] = station_idx
                    uav_finish_t[k] += float(ft_sta) + charge_dwell

                key1 = (uav_loc_type[k], uav_loc_idx[k], 'task_entry', task_idx)
                key2 = ('task_entry', task_idx, 'task_exit', task_idx)
                ft1, e1 = self.T[key1]
                ft2, e2 = self.T[key2]
                srv = float(self.env.tasks_info[task_idx, 6])
                e_total = float(e1) + float(e2) + srv * p_hov
                routes[k].append(task_idx)
                uav_battery[k] -= e_total
                uav_finish_t[k] += float(ft1) + float(ft2) + srv
                uav_loc_type[k] = 'task_exit'
                uav_loc_idx[k] = task_idx
            else:
                continue

        return routes

    def _seed_tw_l_min_detour(self) -> List[List[int]]:
        task_order = sorted(
            self._filter_reachable_tids(range(self.N)),
            key=lambda i: float(self.env.tasks_info[i, 7]),
        )
        routes: List[List[int]] = [[] for _ in range(self.K)]
        uav_loc_type = ['uav'] * self.K
        uav_loc_idx = list(range(self.K))
        uav_battery = [float(self.env.uav_battery[k]) for k in range(self.K)]
        max_battery = float(self.cfg['MAX_BATTERY'])
        p_hov = float(self.cfg.get('P_HOV', 0.0))

        for task_idx in task_order:
            best_k = -1
            best_path = float('inf')
            best_via_station = -1
            key2 = ('task_entry', task_idx, 'task_exit', task_idx)
            for k in range(self.K):
                key1 = (uav_loc_type[k], uav_loc_idx[k], 'task_entry', task_idx)
                if key1 in self.T and key2 in self.T:
                    ft1, e1 = self.T[key1]
                    ft2, e2 = self.T[key2]
                    if np.isfinite(ft1) and np.isfinite(ft2):
                        srv = float(self.env.tasks_info[task_idx, 6])
                        e_total = float(e1) + float(e2) + srv * p_hov
                        if uav_battery[k] >= e_total - 1e-6 and float(ft1) < best_path:
                            best_path = float(ft1)
                            best_k = k
                            best_via_station = -1

                for station_idx in range(self.M):
                    key_sta = (uav_loc_type[k], uav_loc_idx[k], 'station', station_idx)
                    key_from = ('station', station_idx, 'task_entry', task_idx)
                    if key_sta not in self.T or key_from not in self.T or key2 not in self.T:
                        continue
                    ft_sta, e_sta = self.T[key_sta]
                    ft_from, e_from = self.T[key_from]
                    ft2, e2 = self.T[key2]
                    if not np.isfinite(ft_sta) or not np.isfinite(ft_from) or not np.isfinite(ft2):
                        continue
                    if uav_battery[k] < float(e_sta) - 1e-6:
                        continue
                    srv = float(self.env.tasks_info[task_idx, 6])
                    e_after_charge = float(e_from) + float(e2) + srv * p_hov
                    if max_battery < e_after_charge - 1e-6:
                        continue
                    path_inc = float(ft_sta) + float(ft_from)
                    if path_inc < best_path:
                        best_path = path_inc
                        best_k = k
                        best_via_station = station_idx

            if best_k >= 0:
                k = best_k
                if best_via_station >= 0:
                    routes[k].append(self.N + best_via_station)
                    uav_battery[k] = max_battery
                    uav_loc_type[k] = 'station'
                    uav_loc_idx[k] = best_via_station
                key1 = (uav_loc_type[k], uav_loc_idx[k], 'task_entry', task_idx)
                _, e1 = self.T[key1]
                _, e2 = self.T[key2]
                srv = float(self.env.tasks_info[task_idx, 6])
                routes[k].append(task_idx)
                uav_battery[k] -= float(e1) + float(e2) + srv * p_hov
                uav_loc_type[k] = 'task_exit'
                uav_loc_idx[k] = task_idx
            else:
                continue
        return routes

    def _seed_tw_path_force_complete(self) -> List[List[int]]:
        return self._force_complete_routes(self._seed_tw_l_min_detour())

    def _seed_traditional_cheapest_earliest_deadline(self) -> List[List[int]]:
        routes: List[List[int]] = [[] for _ in range(self.K)]
        task_order = sorted(
            self._filter_reachable_tids(range(self.N)),
            key=self._traditional_seed_task_order_key,
        )
        for tid in task_order:
            best = self._best_insertion_for_task(routes, int(tid))
            if best is None:
                target_k = min(range(self.K), key=lambda kk: len(routes[kk]))
                routes[target_k].append(int(tid))
            else:
                k, pos, seq = best
                for off, action in enumerate(seq):
                    routes[k].insert(pos + off, int(action))
                routes = self._clean_redundant_stations(routes)
        return self._clean_redundant_stations(routes)

    def _traditional_seed_task_order_key(self, tid: int) -> Tuple[float, float, float, int]:
        tw_l = float(self.env.tasks_info[tid, 8])
        tw_e = float(self.env.tasks_info[tid, 7])
        priority = (
            float(self.env.tasks_info[tid, 10])
            if self.env.tasks_info.shape[1] > 10 else 1.0
        )
        return (tw_l, tw_e, -priority, int(tid))

    def _seed_spatial_cluster(self) -> List[List[int]]:
        task_ids = self._filter_reachable_tids(range(self.N))
        if not task_ids:
            return [[] for _ in range(self.K)]
        task_xy = np.array([self.env.tasks_info[i, 0:2] for i in task_ids], dtype=np.float64)
        centers = np.array([self.env.uav_pos[k][:2] for k in range(self.K)], dtype=np.float64)
        if task_ids and np.linalg.norm(centers - centers[0:1], axis=1).max() < 1e-3:
            idx_sorted = np.argsort(task_xy[:, 0])
            chosen = [
                int(idx_sorted[int(i * (len(task_ids) - 1) / max(self.K - 1, 1))])
                for i in range(self.K)
            ]
            centers = task_xy[chosen].copy()

        assignments = np.zeros(len(task_ids), dtype=np.int32)
        for _ in range(5):
            for idx in range(len(task_ids)):
                assignments[idx] = int(np.argmin(np.linalg.norm(centers - task_xy[idx:idx + 1], axis=1)))
            for k in range(self.K):
                mask = assignments == k
                if mask.any():
                    centers[k] = task_xy[mask].mean(axis=0)

        cluster_tasks = {k: [] for k in range(self.K)}
        for idx, tid in enumerate(task_ids):
            cluster_tasks[int(assignments[idx])].append(int(tid))
        for k in range(self.K):
            cluster_tasks[k].sort(key=lambda i: float(self.env.tasks_info[i, 7]))
        return self._build_routes_from_assignments(cluster_tasks)

    def _seed_line_partition(self) -> List[List[int]]:
        task_ids = self._filter_reachable_tids(range(self.N))
        task_lines = [int(self.env.tasks_info[i, 9]) for i in task_ids]
        unique_lines = sorted(set(task_lines))
        line_to_uav = {line: idx % self.K for idx, line in enumerate(unique_lines)}
        cluster_tasks = {k: [] for k in range(self.K)}
        for tid, line in zip(task_ids, task_lines):
            cluster_tasks[line_to_uav[line]].append(int(tid))
        for k in range(self.K):
            cluster_tasks[k].sort(
                key=lambda i: (int(self.env.tasks_info[i, 9]), float(self.env.tasks_info[i, 0]))
            )
        return self._build_routes_from_assignments(cluster_tasks)

    def _seed_priority_urgency(self) -> List[List[int]]:
        def urgency(i: int) -> float:
            priority = float(self.env.tasks_info[i, 10]) if self.env.tasks_info.shape[1] > 10 else 1.0
            span = max(float(self.env.tasks_info[i, 8] - self.env.tasks_info[i, 7]), 1e-6)
            return -priority / span

        routes: List[List[int]] = [[] for _ in range(self.K)]
        for tid in sorted(self._filter_reachable_tids(range(self.N)), key=urgency):
            best = self._best_insertion_for_task(routes, int(tid))
            if best is None:
                continue
            else:
                k, pos, seq = best
                for off, action in enumerate(seq):
                    routes[k].insert(pos + off, int(action))
                routes = self._clean_redundant_stations(routes)
        return routes

    def _build_routes_from_assignments(self, cluster_tasks: Dict[int, List[int]]) -> List[List[int]]:
        routes: List[List[int]] = [[] for _ in range(self.K)]
        for k, tids in cluster_tasks.items():
            for tid in self._filter_reachable_tids(tids):
                if self.xlarge_fast_mode:
                    best = self._best_insertion_for_task(
                        routes,
                        int(tid),
                        allowed_uavs=[int(k)],
                        max_gap_candidates=max(1, self.xlarge_seed_route_gap_cand),
                    )
                    if best is None:
                        routes[int(k)].append(int(tid))
                    else:
                        kk, pos, seq = best
                        for off, action in enumerate(seq):
                            routes[kk].insert(pos + off, int(action))
                    routes = self._clean_redundant_stations(routes)
                    continue

                best_seq = None
                best_cost = float('inf')
                best_pos = 0
                for pos in range(len(routes[k]) + 1):
                    for seq in self._generate_insert_sequences(k, routes[k], pos, int(tid)):
                        trial = [list(r) for r in routes]
                        for off, action in enumerate(seq):
                            trial[k].insert(pos + off, int(action))
                        trial = self._clean_redundant_stations(trial)
                        cost = self._evaluate(trial)
                        if cost < best_cost:
                            best_cost = cost
                            best_seq = seq
                            best_pos = pos
                if best_seq is None:
                    continue
                else:
                    for off, action in enumerate(best_seq):
                        routes[k].insert(best_pos + off, int(action))
                    routes = self._clean_redundant_stations(routes)
        return routes

    def _best_insertion_for_task(
        self,
        routes: List[List[int]],
        tid: int,
        allowed_uavs: Optional[List[int]] = None,
        max_gap_candidates: Optional[int] = None,
    ) -> Optional[Tuple[int, int, List[int]]]:
        if not self._task_is_static_reachable(int(tid)):
            return None
        if self.xlarge_fast_mode:
            candidates = self._xlarge_insertion_candidates(
                routes,
                int(tid),
                max_gap_candidates=max(
                    1,
                    self.xlarge_seed_insert_gap_cand
                    if max_gap_candidates is None else int(max_gap_candidates),
                ),
                allowed_uavs=allowed_uavs,
            )
            if not candidates:
                return None
            best = candidates[0]
            return int(best['uav']), int(best['pos']), list(best['seq'])
        best_choice = None
        best_cost = float('inf')
        uavs = range(self.K) if allowed_uavs is None else [int(k) for k in allowed_uavs]
        for k in uavs:
            for pos in range(len(routes[k]) + 1):
                for seq in self._generate_insert_sequences(k, routes[k], pos, tid):
                    trial = [list(r) for r in routes]
                    for off, action in enumerate(seq):
                        trial[k].insert(pos + off, int(action))
                    trial = self._clean_redundant_stations(trial)
                    cost = self._evaluate(trial)
                    if cost < best_cost:
                        best_cost = cost
                        best_choice = (k, pos, seq)
        return best_choice

    def _xlarge_gap_score(
        self,
        k: int,
        route: List[int],
        pos: int,
        tid: int,
        prefix_states: Optional[List[Dict]] = None,
    ) -> float:
        prefix_state = (
            prefix_states[pos]
            if prefix_states is not None else self._route_prefix_states(k, route)[pos]
        )
        next_action = route[pos] if pos < len(route) else None
        gap = {
            'uav': k,
            'pos': pos,
            'start_time': float(prefix_state['time']),
            'start_node': (prefix_state['prev_type'], prefix_state['prev_idx']),
            'next_action': None if next_action is None else int(next_action),
        }
        score = self._approx_gap_score(gap, int(tid))
        if np.isfinite(score):
            return float(score)

        best_station_score = float('inf')
        for station_idx in self._candidate_stations_for_insert(k, route, pos, tid):
            ft_a, _ = self._travel(gap['start_node'], ('station', int(station_idx)))
            ft_b, _ = self._travel(('station', int(station_idx)), ('task_entry', int(tid)))
            if np.isfinite(ft_a) and np.isfinite(ft_b):
                best_station_score = min(best_station_score, float(ft_a) + float(ft_b))
        return best_station_score

    def _xlarge_sequence_insert_score(
        self,
        k: int,
        route: List[int],
        pos: int,
        seq: List[int],
        prefix_state: Dict,
    ) -> Tuple[float, float, int]:
        cfg = self.cfg
        max_battery = float(cfg.get('MAX_BATTERY', 0.0))
        charge_rate = float(cfg.get('CHARGE_RATE', 1.0))
        charge_t = 0.5 * max_battery / max(charge_rate, 1e-6)
        p_hov = float(cfg.get('P_HOV', 0.0))

        prev_node = (prefix_state['prev_type'], prefix_state['prev_idx'])
        current_time = float(prefix_state.get('time', 0.0))
        battery = float(prefix_state.get('battery', max_battery))
        path_time = 0.0
        late_risk = 0.0
        station_visits = 0

        for raw_action in seq:
            action = int(raw_action)
            if 0 <= action < self.N:
                ft1, e1 = self._travel(prev_node, ('task_entry', action))
                ft2, e2 = self._travel(('task_entry', action), ('task_exit', action))
                if not np.isfinite(ft1) or not np.isfinite(ft2):
                    return float('inf'), float('inf'), station_visits
                srv = float(self.env.tasks_info[action, 6])
                arrival = current_time + float(ft1)
                tw_l = float(self.env.tasks_info[action, 8])
                priority = (
                    float(self.env.tasks_info[action, 10])
                    if self.env.tasks_info.shape[1] > 10 else 1.0
                )
                late_risk += max(0.0, arrival - tw_l) * max(priority, 1.0)
                path_time += float(ft1) + float(ft2) + srv
                current_time = arrival + float(ft2) + srv
                battery -= float(e1) + float(e2) + srv * p_hov
                prev_node = ('task_exit', action)
            elif self.N <= action < self.N + self.M:
                station_idx = action - self.N
                ft, e = self._travel(prev_node, ('station', station_idx))
                if not np.isfinite(ft):
                    return float('inf'), float('inf'), station_visits
                path_time += float(ft) + charge_t
                current_time += float(ft) + charge_t
                battery = max_battery
                station_visits += 1
                prev_node = ('station', station_idx)

        next_node = self._action_as_next_node(route[pos] if pos < len(route) else None)
        if next_node is not None:
            ft_next, _ = self._travel(prev_node, next_node)
            if not np.isfinite(ft_next):
                return float('inf'), float('inf'), station_visits
            path_time += float(ft_next)

        energy_shortfall = max(0.0, -battery)
        score = path_time + 5.0 * late_risk + 0.1 * energy_shortfall + 0.01 * len(route)
        return float(score), float(late_risk), int(station_visits)

    def _xlarge_insertion_candidates(
        self,
        routes: List[List[int]],
        tid: int,
        max_gap_candidates: Optional[int] = None,
        allowed_uavs: Optional[List[int]] = None,
        exact_eval: bool = True,
    ) -> List[Dict]:
        if not self._task_is_static_reachable(int(tid)):
            return []
        if self._work_time_low(0.25):
            return []
        if max_gap_candidates is None:
            max_gap_candidates = self.xlarge_insert_gap_cand

        gaps = []
        prefix_by_gap: Dict[Tuple[int, int], Dict] = {}
        uavs = range(self.K) if allowed_uavs is None else [int(k) for k in allowed_uavs]
        for k in uavs:
            if self._work_time_low(0.25):
                break
            route = routes[k]
            prefix_states = self._route_prefix_states(k, route)
            for pos in range(len(route) + 1):
                if self._work_time_low(0.25):
                    break
                if self._candidate_blocked_by_no_return(tid, k):
                    continue
                score = self._xlarge_gap_score(k, route, pos, tid, prefix_states)
                if np.isfinite(score):
                    gaps.append((float(score), k, pos))
                    prefix_by_gap[(int(k), int(pos))] = prefix_states[pos]
        if not gaps:
            return []

        gaps.sort(key=lambda item: (item[0], len(routes[item[1]]), item[1], item[2]))
        keep = max(1, int(max_gap_candidates))
        chosen_gaps = gaps[:keep]
        if len(gaps) > keep and keep >= 6:
            tail_pool = gaps[keep:]
            n_random = min(len(tail_pool), max(1, keep // 5))
            chosen_gaps.extend(self._rng.sample(tail_pool, n_random))

        candidates: List[Dict] = []
        for _, k, pos in chosen_gaps:
            if self._work_time_low(0.25):
                break
            route = routes[k]
            seqs = self._generate_insert_sequences(k, route, pos, tid)
            if self.xlarge_fast_mode and self.xlarge_max_seqs_per_gap > 0:
                seqs = seqs[: max(1, self.xlarge_max_seqs_per_gap)]
            for seq in seqs:
                if self._work_time_low(0.25):
                    break
                trial = [list(r) for r in routes]
                for off, action in enumerate(seq):
                    trial[k].insert(pos + off, int(action))
                trial = self._clean_redundant_stations(trial)
                prefix_state = prefix_by_gap.get((int(k), int(pos)), {})
                approx_score, late_risk, seq_station_visits = self._xlarge_sequence_insert_score(
                    k,
                    route,
                    pos,
                    [int(action) for action in seq],
                    prefix_state,
                )
                if not np.isfinite(approx_score):
                    continue
                if exact_eval:
                    cost, bd = self._evaluate(trial, strict=True, return_breakdown=True)
                    if not np.isfinite(cost):
                        continue
                    station_visits = sum(
                        1
                        for r in trial
                        for action in r
                        if self.N <= int(action) < self.N + self.M
                    )
                    sort_key = (
                        float(cost),
                        float(bd.get('foj_path_cost', 0.0)),
                        float(bd.get('foj_tw_penalty', 0.0)),
                        float(bd.get('route_time_std_proxy', 0.0)),
                        int(station_visits),
                    )
                else:
                    cost = float(approx_score)
                    bd = {
                        'xlarge_approx_insert_score': float(approx_score),
                        'xlarge_approx_late_risk': float(late_risk),
                    }
                    sort_key = (
                        float(approx_score),
                        float(late_risk),
                        int(seq_station_visits),
                        len(trial[k]),
                        int(k),
                        int(pos),
                    )
                candidates.append({
                    'cost': float(cost),
                    'breakdown': bd,
                    'uav': int(k),
                    'pos': int(pos),
                    'seq': [int(action) for action in seq],
                    'trial': trial,
                    'sort_key': sort_key,
                })

        candidates.sort(key=lambda item: item['sort_key'])
        if (
            self.xlarge_fast_mode
            and not exact_eval
            and self.xlarge_repair_exact_top_k > 0
            and candidates
        ):
            refined: List[Dict] = []
            for cand in candidates[: max(1, self.xlarge_repair_exact_top_k)]:
                if self._work_time_low(0.25):
                    break
                exact_cost, exact_bd = self._evaluate(
                    cand['trial'],
                    strict=True,
                    return_breakdown=True,
                )
                if not np.isfinite(exact_cost):
                    continue
                station_visits = sum(
                    1
                    for r in cand['trial']
                    for action in r
                    if self.N <= int(action) < self.N + self.M
                )
                exact_item = dict(cand)
                exact_item['cost'] = float(exact_cost)
                exact_item['breakdown'] = exact_bd
                exact_item['sort_key'] = (
                    float(exact_cost),
                    float(exact_bd.get('foj_energy_penalty', 0.0)),
                    float(exact_bd.get('foj_unreachable_penalty', 0.0)),
                    float(exact_bd.get('foj_revisit_penalty', 0.0)),
                    float(exact_bd.get('foj_horizon_penalty', 0.0)),
                    float(exact_bd.get('foj_path_cost', 0.0)),
                    float(exact_bd.get('foj_tw_penalty', 0.0)),
                    int(station_visits),
                )
                refined.append(exact_item)
            if refined:
                refined.sort(key=lambda item: item['sort_key'])
                return refined
        return candidates

    def _append_task_to_shortest_with_station(
        self,
        routes: List[List[int]],
        tid: int,
    ) -> List[List[int]]:
        new = [list(route) for route in routes]
        k = min(
            range(self.K),
            key=lambda kk: (
                sum(1 for action in new[kk] if 0 <= int(action) < self.N),
                len(new[kk]),
                kk,
            ),
        )
        prev_action = new[k][-1] if new[k] else None
        prev_node = self._action_as_prev_node(k, prev_action)
        station_idx = self._best_completion_station(prev_node, int(tid))
        if station_idx is not None:
            new[k].append(self.N + int(station_idx))
        new[k].append(int(tid))
        return self._clean_redundant_stations(new)

    # =========================================================================
    # 路由辅助
    # =========================================================================

    def _compute_static_reachable_tasks(self) -> set:
        reachable = set()
        for tid in range(self.N):
            ft_srv, _ = self.T.get(
                ('task_entry', tid, 'task_exit', tid),
                (float('inf'), float('inf')),
            )
            if not np.isfinite(ft_srv):
                continue

            has_source = False
            for k in range(self.K):
                ft, _ = self.T.get(
                    ('uav', k, 'task_entry', tid),
                    (float('inf'), float('inf')),
                )
                if np.isfinite(ft):
                    has_source = True
                    break
            if not has_source:
                for m in range(self.M):
                    ft, _ = self.T.get(
                        ('station', m, 'task_entry', tid),
                        (float('inf'), float('inf')),
                    )
                    if np.isfinite(ft):
                        has_source = True
                        break
            if has_source:
                reachable.add(int(tid))
        return reachable

    def _task_is_static_reachable(self, tid: int) -> bool:
        if self.static_reachable_tasks is None:
            return True
        return int(tid) in self.static_reachable_tasks

    def _filter_reachable_tids(self, tids) -> List[int]:
        return [
            int(tid)
            for tid in tids
            if 0 <= int(tid) < self.N and self._task_is_static_reachable(int(tid))
        ]

    def _route_signature(self, routes: List[List[int]]) -> Tuple[Tuple[int, ...], ...]:
        return tuple(tuple(int(a) for a in route) for route in routes)

    def _remove_task_ids(self, sol: List[List[int]], tids: List[int]):
        new = [list(route) for route in sol]
        removed = []
        seen = set()
        for tid in tids:
            tid = int(tid)
            if tid in seen:
                continue
            seen.add(tid)
            for k in range(self.K):
                if tid in new[k]:
                    new[k].remove(tid)
                    removed.append(tid)
                    break
        return new, removed

    def _make_repair_context(
        self,
        destroy_name: str,
        original_sol: List[List[int]],
        removed: List[int],
    ) -> Optional[Dict]:
        no_return_ops = {
            'makespan_balance',
            'tail_path_aware',
            'pareto_workload',
            'controlled_split',
        }
        if (
            not self.enable_no_return_repair
            or self.objective_mode != 'aligned_tail'
            or self.destroy_profile != 'domain'
            or destroy_name not in no_return_ops
        ):
            return None

        removed_set = {int(tid) for tid in removed if 0 <= int(tid) < self.N}
        if not removed_set:
            return None
        origin = {}
        for k, route in enumerate(original_sol):
            for action in route:
                tid = int(action)
                if tid in removed_set:
                    origin[tid] = int(k)
        if not origin:
            return None
        try:
            _, breakdown = self._foj_feasible(original_sol, return_breakdown=True)
            route_proxy = [float(x) for x in breakdown.get('route_time_proxy', [])]
            max_proxy = max(route_proxy) if route_proxy else 0.0
            blocked_origins = {
                idx for idx, value in enumerate(route_proxy)
                if value >= max_proxy - 1e-6
            }
        except Exception:
            blocked_origins = set(origin.values())
        return {
            'destroy_op': destroy_name,
            'origin': origin,
            'removed': removed_set,
            'blocked_origins': blocked_origins,
        }

    def _candidate_blocked_by_no_return(self, tid: int, k: int) -> bool:
        ctx = self._active_repair_context
        if not ctx:
            return False
        origin_k = int(ctx.get('origin', {}).get(int(tid), -1))
        if origin_k not in ctx.get('blocked_origins', set()):
            return False
        return origin_k == int(k)

    def _insertion_late_risk(
        self,
        k: int,
        route: List[int],
        pos: int,
        tid: int,
        prefix_states: Optional[List[Dict]] = None,
    ) -> float:
        if self.search_late_risk_weight <= 0.0:
            return 0.0
        try:
            state = (
                prefix_states[pos]
                if prefix_states is not None and pos < len(prefix_states)
                else self._route_prefix_states(k, route)[pos]
            )
            ft, _ = self._travel(
                (state['prev_type'], state['prev_idx']),
                ('task_entry', int(tid)),
            )
            if not np.isfinite(ft):
                return self.infeas_penalty
            arrival = float(state['time']) + float(ft)
            tw_e = float(self.env.tasks_info[int(tid), 7])
            tw_l = float(self.env.tasks_info[int(tid), 8])
            priority = (
                float(self.env.tasks_info[int(tid), 10])
                if self.env.tasks_info.shape[1] > 10 else 1.0
            )
            span = max(tw_l - tw_e, 1e-6)
            slack = tw_l - arrival
            if slack < 0.0:
                return priority * (-slack)
            risk_margin = 0.15 * span
            if slack < risk_margin:
                return priority * 0.25 * (risk_margin - slack)
            return 0.0
        except Exception:
            return 0.0

    def _is_point_task(self, tid: int) -> bool:
        entry = self.env.tasks_info[tid, 0:3]
        exit_ = self.env.tasks_info[tid, 3:6]
        return float(np.linalg.norm(entry - exit_)) < 1.0

    def _action_as_prev_node(self, k: int, action):
        if action is None:
            return ('uav', k)
        action = int(action)
        if 0 <= action < self.N:
            return ('task_exit', action)
        if self.N <= action < self.N + self.M:
            return ('station', action - self.N)
        raise ValueError(f'bad action {action}')

    def _action_as_next_node(self, action):
        if action is None:
            return None
        action = int(action)
        if 0 <= action < self.N:
            return ('task_entry', action)
        if self.N <= action < self.N + self.M:
            return ('station', action - self.N)
        raise ValueError(f'bad action {action}')

    def _travel(self, src, dst):
        if src is None or dst is None:
            return 0.0, 0.0
        return self.T.get((src[0], src[1], dst[0], dst[1]), (float('inf'), float('inf')))

    def _candidate_stations_for_insert(
        self,
        k: int,
        route: List[int],
        pos: int,
        tid: int,
    ) -> List[int]:
        if not self._task_is_static_reachable(int(tid)):
            return []
        prev_action = route[pos - 1] if pos > 0 else None
        next_action = route[pos] if pos < len(route) else None
        prev_node = self._action_as_prev_node(k, prev_action)
        next_node = self._action_as_next_node(next_action)

        scored: List[Tuple[float, int]] = []
        for station_idx in range(self.M):
            sta = ('station', station_idx)
            ft_a, _ = self._travel(prev_node, sta)
            ft_b, _ = self._travel(sta, ('task_entry', tid))
            before_score = float(ft_a) + float(ft_b)

            ft_c, _ = self._travel(('task_exit', tid), sta)
            if next_node is None:
                after_score = float(ft_c)
            else:
                ft_d, _ = self._travel(sta, next_node)
                after_score = float(ft_c) + float(ft_d)

            score = min(before_score, after_score)
            if np.isfinite(score):
                scored.append((score, station_idx))

        scored.sort(key=lambda item: item[0])
        return [station_idx for _, station_idx in scored[: self.station_cand]]

    def _generate_insert_sequences(
        self,
        k: int,
        route: List[int],
        pos: int,
        tid: int,
    ) -> List[List[int]]:
        if not self._task_is_static_reachable(int(tid)):
            return []
        variants = [[int(tid)]]
        for station_idx in self._candidate_stations_for_insert(k, route, pos, tid):
            variants.append([self.N + station_idx, int(tid)])
            variants.append([int(tid), self.N + station_idx])

        unique = []
        seen = set()
        for seq in variants:
            sig = tuple(int(a) for a in seq)
            if sig in seen:
                continue
            seen.add(sig)
            unique.append([int(a) for a in seq])
        return unique

    def _clean_redundant_stations(self, routes: List[List[int]]) -> List[List[int]]:
        cleaned = []
        for route in routes:
            nr = []
            for action in route:
                action = int(action)
                if nr and self.N <= action < self.N + self.M and nr[-1] == action:
                    continue
                nr.append(action)
            cleaned.append(nr)
        return cleaned

    def _route_prefix_states(self, k: int, route: List[int]) -> List[Dict]:
        """返回 route 每个 gap 的前缀状态，用于局部精修与微型 MILP。"""
        cfg = self.cfg
        p_hov = float(cfg.get('P_HOV', 0.0))
        max_battery = float(cfg['MAX_BATTERY'])
        charge_rate = float(cfg.get('CHARGE_RATE', 1.0))
        charge_t = 0.5 * max_battery / max(charge_rate, 1e-6)

        states = [{
            'pos': 0,
            'time': 0.0,
            'battery': float(self.env.uav_battery[k]),
            'prev_type': 'uav',
            'prev_idx': k,
        }]

        t = 0.0
        battery = float(self.env.uav_battery[k])
        prev_type = 'uav'
        prev_idx = k
        for pos, action in enumerate(route, start=1):
            action = int(action)
            if 0 <= action < self.N:
                key1 = (prev_type, prev_idx, 'task_entry', action)
                key2 = ('task_entry', action, 'task_exit', action)
                if key1 in self.T and key2 in self.T:
                    ft1, e1 = self.T[key1]
                    ft2, e2 = self.T[key2]
                    if np.isfinite(ft1) and np.isfinite(ft2):
                        srv = float(self.env.tasks_info[action, 6])
                        t += float(ft1) + float(ft2) + srv
                        battery = max(0.0, battery - float(e1) - float(e2) - srv * p_hov)
                prev_type = 'task_exit'
                prev_idx = action
            elif self.N <= action < self.N + self.M:
                station_idx = action - self.N
                key = (prev_type, prev_idx, 'station', station_idx)
                if key in self.T:
                    ft, e = self.T[key]
                    if np.isfinite(ft):
                        t += float(ft) + charge_t
                        battery = max_battery
                prev_type = 'station'
                prev_idx = station_idx

            states.append({
                'pos': pos,
                'time': t,
                'battery': battery,
                'prev_type': prev_type,
                'prev_idx': prev_idx,
            })
        return states

    def _gap_contexts(self, routes: List[List[int]]) -> List[Dict]:
        gaps = []
        for k in range(self.K):
            prefix_states = self._route_prefix_states(k, routes[k])
            for pos in range(len(routes[k]) + 1):
                next_action = routes[k][pos] if pos < len(routes[k]) else None
                gaps.append({
                    'gap_id': len(gaps),
                    'uav': k,
                    'pos': pos,
                    'start_time': float(prefix_states[pos]['time']),
                    'start_node': (
                        prefix_states[pos]['prev_type'],
                        prefix_states[pos]['prev_idx'],
                    ),
                    'next_action': None if next_action is None else int(next_action),
                })
        return gaps

    def _approx_gap_score(self, gap: Dict, tid: int) -> float:
        start_node = gap['start_node']
        next_action = gap['next_action']
        ft_a, _ = self._travel(start_node, ('task_entry', tid))
        if not np.isfinite(ft_a):
            return float('inf')
        ft_b, _ = self._travel(('task_entry', tid), ('task_exit', tid))
        if not np.isfinite(ft_b):
            return float('inf')
        score = float(ft_a) + float(ft_b)
        if next_action is not None:
            next_node = self._action_as_next_node(next_action)
            ft_c, _ = self._travel(('task_exit', tid), next_node)
            if not np.isfinite(ft_c):
                return float('inf')
            score += float(ft_c)
        return score

    def _insert_task_at_gap(self, routes: List[List[int]], gap: Dict, ordered_tasks: List[int]) -> List[List[int]]:
        trial = [list(route) for route in routes]
        k = int(gap['uav'])
        pos = int(gap['pos'])
        cursor = pos
        for tid in self._filter_reachable_tids(ordered_tasks):
            best_seq = None
            best_cost = float('inf')
            for seq in self._generate_insert_sequences(k, trial[k], cursor, int(tid)):
                candidate = [list(route) for route in trial]
                for off, action in enumerate(seq):
                    candidate[k].insert(cursor + off, int(action))
                candidate = self._clean_redundant_stations(candidate)
                cost = self._evaluate(candidate)
                if cost < best_cost:
                    best_cost = cost
                    best_seq = seq
            if best_seq is None:
                continue
            else:
                for off, action in enumerate(best_seq):
                    trial[k].insert(cursor + off, int(action))
                cursor += len(best_seq)
        return self._clean_redundant_stations(trial)

    def _gap_station_detour(self, route: List[int], pos: int, k: int) -> float:
        action = int(route[pos])
        if not (self.N <= action < self.N + self.M):
            return 0.0
        prev_action = route[pos - 1] if pos > 0 else None
        next_action = route[pos + 1] if pos + 1 < len(route) else None
        prev_node = self._action_as_prev_node(k, prev_action)
        sta_node = ('station', action - self.N)
        ft1, _ = self._travel(prev_node, sta_node)
        detour = float(ft1) if np.isfinite(ft1) else self.infeas_penalty
        if next_action is not None:
            next_node = self._action_as_next_node(next_action)
            ft2, _ = self._travel(sta_node, next_node)
            direct, _ = self._travel(prev_node, next_node)
            if np.isfinite(ft2):
                detour += float(ft2)
            if np.isfinite(direct):
                detour -= float(direct)
        return detour

    def _route_task_counts(self, routes: List[List[int]]) -> List[int]:
        return [
            sum(1 for action in route if 0 <= int(action) < self.N)
            for route in routes
        ]

    def _missing_task_ids(self, routes: List[List[int]]) -> List[int]:
        present = {
            int(action)
            for route in routes
            for action in route
            if 0 <= int(action) < self.N
        }
        return [tid for tid in range(self.N) if tid not in present]

    def _best_completion_station(self, prev_node, tid: int) -> Optional[int]:
        best_station = None
        best_score = float('inf')
        for station_idx in range(self.M):
            sta = ('station', station_idx)
            ft_to_sta, _ = self._travel(prev_node, sta)
            ft_to_task, _ = self._travel(sta, ('task_entry', int(tid)))
            score = float(ft_to_sta) + float(ft_to_task)
            if np.isfinite(score) and score < best_score:
                best_score = score
                best_station = station_idx
        return best_station

    def _force_complete_routes(self, routes: List[List[int]]) -> List[List[int]]:
        """Ensure FORCE_COMPLETE runs return routes containing every task."""
        new = [list(route) for route in routes]
        missing = self._missing_task_ids(new)
        if not missing:
            return new

        route_load = self._route_task_counts(new)
        for tid in missing:
            k = min(range(self.K), key=lambda kk: (route_load[kk], len(new[kk]), kk))
            prev_action = new[k][-1] if new[k] else None
            prev_node = self._action_as_prev_node(k, prev_action)
            station_idx = self._best_completion_station(prev_node, int(tid))
            if station_idx is not None:
                new[k].append(self.N + int(station_idx))
            new[k].append(int(tid))
            route_load[k] += 1

        return self._clean_redundant_stations(new)

    def _task_duration_proxy(self, tid: int) -> float:
        key = ('task_entry', int(tid), 'task_exit', int(tid))
        if key not in self.T:
            return 1.0
        ft2, _ = self.T[key]
        srv = float(self.env.tasks_info[int(tid), 6])
        if not np.isfinite(ft2):
            return max(1.0, srv)
        return max(1.0, float(ft2) + srv)

    def _longest_route_idx_from_breakdown(self, breakdown: Dict) -> int:
        proxy = breakdown.get('route_time_proxy', [])
        if not proxy:
            return 0
        vals = [float(x) for x in proxy]
        return int(max(range(len(vals)), key=lambda idx: vals[idx]))

    def _route_static_costs(self, routes: List[List[int]]) -> List[float]:
        costs = []
        for k in range(self.K):
            tmp = [[] for _ in range(self.K)]
            tmp[k] = list(routes[k])
            _, breakdown = self._foj_feasible(tmp, return_breakdown=True)
            costs.append(float(self._search_cost_from_breakdown(breakdown)))
        return costs

    def _build_trace_entry(
        self,
        it: int,
        destroy_name: str,
        repair_name: str,
        q: int,
        before_bd: Dict,
        destroy_bd: Dict,
        repair_bd: Dict,
        after_bd: Dict,
        accepted: bool,
        improved_best: bool,
        elapsed_sec: float = 0.0,
        score: float = 0.0,
        temperature: float = 0.0,
        stagnation: int = 0,
        current_cost_after: float = 0.0,
        best_cost_after: float = 0.0,
        destroy_weight: float = 0.0,
        repair_weight: float = 0.0,
    ) -> Dict:
        return {
            'iter': int(it),
            'elapsed_sec': float(elapsed_sec),
            'destroy_op': destroy_name,
            'repair_op': repair_name,
            'q': int(q),
            'cost_before': float(before_bd.get('search_cost', float('inf'))),
            'cost_after_destroy': float(destroy_bd.get('search_cost', float('inf'))),
            'cost_after_repair': float(repair_bd.get('search_cost', float('inf'))),
            'cost_after_ls': float(after_bd.get('search_cost', float('inf'))),
            'current_cost_after': float(current_cost_after),
            'best_cost_after': float(best_cost_after),
            'tail_before': float(before_bd.get('tail_proxy', 0.0)),
            'tail_after_destroy': float(destroy_bd.get('tail_proxy', 0.0)),
            'tail_after_repair': float(repair_bd.get('tail_proxy', 0.0)),
            'tail_after_ls': float(after_bd.get('tail_proxy', 0.0)),
            'imbalance_before': float(before_bd.get('route_time_std_proxy', 0.0)),
            'imbalance_after_destroy': float(destroy_bd.get('route_time_std_proxy', 0.0)),
            'imbalance_after_repair': float(repair_bd.get('route_time_std_proxy', 0.0)),
            'imbalance_after_ls': float(after_bd.get('route_time_std_proxy', 0.0)),
            'accepted': bool(accepted),
            'improved_best': bool(improved_best),
            'score': float(score),
            'temperature': float(temperature),
            'stagnation': int(stagnation),
            'destroy_weight': float(destroy_weight),
            'repair_weight': float(repair_weight),
        }

    def _build_operator_stats(self) -> List[Dict]:
        rows: List[Dict] = []
        for idx, (name, _) in enumerate(self.destroy_ops):
            history = [float(x) for x in self.d_score_history[idx]]
            rows.append({
                'operator_type': 'destroy',
                'operator_name': name,
                'total_count': int(self.d_total_count[idx]),
                'final_weight': float(self.d_weights[idx]),
                'score_window_size': int(len(history)),
                'score_window_mean': float(np.mean(history)) if history else 0.0,
            })
        for idx, (name, _) in enumerate(self.repair_ops):
            history = [float(x) for x in self.r_score_history[idx]]
            rows.append({
                'operator_type': 'repair',
                'operator_name': name,
                'total_count': int(self.r_total_count[idx]),
                'final_weight': float(self.r_weights[idx]),
                'score_window_size': int(len(history)),
                'score_window_mean': float(np.mean(history)) if history else 0.0,
            })
        return rows

    def _hamming_distance(self, sol_a: List[List[int]], sol_b: List[List[int]]) -> int:
        owner_a = [-1] * self.N
        owner_b = [-1] * self.N
        for k, route in enumerate(sol_a):
            for action in route:
                action = int(action)
                if 0 <= action < self.N:
                    owner_a[action] = k
        for k, route in enumerate(sol_b):
            for action in route:
                action = int(action)
                if 0 <= action < self.N:
                    owner_b[action] = k
        return sum(1 for tid in range(self.N) if owner_a[tid] != owner_b[tid])

    def _update_elite_pool(self, routes: List[List[int]], cost: float, force: bool = False):
        sig = self._route_signature(routes)
        for item in self.elite_pool:
            if item['signature'] == sig:
                if cost < item['cost'] - 1e-9:
                    item['cost'] = float(cost)
                    item['routes'] = deepcopy(routes)
                return

        if not force and self.elite_pool:
            similar = min(
                self.elite_pool,
                key=lambda item: self._hamming_distance(routes, item['routes']),
            )
            min_dist = self._hamming_distance(routes, similar['routes'])
            if min_dist < self.hamming_threshold:
                if cost < similar['cost'] - 1e-3:
                    similar['cost'] = float(cost)
                    similar['signature'] = sig
                    similar['routes'] = deepcopy(routes)
                    self.elite_pool.sort(key=lambda item: item['cost'])
                return

        self.elite_pool.append({
            'cost': float(cost),
            'signature': sig,
            'routes': deepcopy(routes),
        })
        self.elite_pool.sort(key=lambda item: item['cost'])
        if len(self.elite_pool) > self.elite_pool_size:
            self.elite_pool = self.elite_pool[: self.elite_pool_size]

    def _select_diverse_elite_partner(self, routes: List[List[int]]):
        if not self.elite_pool:
            return None
        sig = self._route_signature(routes)
        candidates = [item for item in self.elite_pool if item['signature'] != sig]
        if not candidates:
            return None
        scored = [
            (self._hamming_distance(routes, item['routes']), item)
            for item in candidates
        ]
        scored.sort(key=lambda item: -item[0])
        top = scored[: min(len(scored), 3)]
        return deepcopy(self._rng.choice(top)[1]['routes'])

    def _select_elite_partner(self, routes: List[List[int]]):
        return self._select_diverse_elite_partner(routes)

    def _path_relink(self, current: List[List[int]], target: List[List[int]]) -> List[List[int]]:
        trial = [list(route) for route in current]
        best = [list(route) for route in current]
        best_cost = self._evaluate(best)
        for k in range(min(self.K, len(target))):
            target_tasks = [int(a) for a in target[k] if 0 <= int(a) < self.N]
            if len(target_tasks) < 2:
                continue
            block_len = min(max(2, len(target_tasks) // 2), 5)
            start = self._rng.randint(0, max(0, len(target_tasks) - block_len))
            block = target_tasks[start:start + block_len]
            partial, removed = self._remove_task_ids(trial, block)
            rebuilt = self._repair_corridor_block(partial, removed)
            rebuilt = self._local_search(
                rebuilt,
                max_passes=max(1, self.local_search_passes // 2),
            )
            rebuilt_cost = self._evaluate(rebuilt)
            if rebuilt_cost < best_cost - 1e-9:
                best = rebuilt
                best_cost = rebuilt_cost
            trial = rebuilt
        return best

    def _lahc_accept(self, new_cost: float, cur_cost: float) -> bool:
        if not self.use_lahc or not self.lahc_buffer:
            return False
        oldest = float(self.lahc_buffer[0])
        if new_cost < oldest - 1e-9:
            return True
        if new_cost < cur_cost - 1e-9:
            return True
        best_ref = min(float(x) for x in self.lahc_buffer)
        return (
            new_cost <= best_ref * (1.0 + self.rrt_deviation)
            and self._rng.random() < 0.30
        )

    def _lahc_update(self, cost: float):
        if len(self.lahc_buffer) >= self.lahc_length:
            self.lahc_buffer.popleft()
        self.lahc_buffer.append(float(cost))

    def _reset_lahc_buffer(self, cost: float, inflate: float = 1.05):
        self.lahc_buffer.clear()
        seed_cost = float(cost) * float(inflate)
        for _ in range(self.lahc_length):
            self.lahc_buffer.append(seed_cost)

    def _soft_restart(self, best_cost: float):
        seed_cost = float(best_cost) * 1.10
        for _ in range(max(1, self.lahc_length // 3)):
            self.lahc_buffer.append(seed_cost)

    def _mid_restart(
        self,
        cur_sol: List[List[int]],
        cur_cost: float,
        best_sol: List[List[int]],
        best_cost: float,
    ) -> Tuple[List[List[int]], float, Dict]:
        if not self.allow_full_local_search:
            bd = self._evaluate(best_sol, strict=True, return_breakdown=True)[1]
            return deepcopy(best_sol), best_cost, bd
        partner = self._select_diverse_elite_partner(cur_sol)
        if partner is not None:
            relinked = self._path_relink(cur_sol, partner)
            relinked = self._clean_redundant_stations(relinked)
            relinked = self._local_search(relinked, max_passes=1)
            cost, bd = self._evaluate(relinked, strict=True, return_breakdown=True)
            if cost <= cur_cost * 1.005:
                return relinked, cost, bd
        bd = self._evaluate(best_sol, strict=True, return_breakdown=True)[1]
        return deepcopy(best_sol), best_cost, bd

    def _hard_restart(self) -> Tuple[List[List[int]], float, Dict]:
        if self.seed_used_idx < len(self.seed_pool):
            sol = deepcopy(self.seed_pool[self.seed_used_idx])
            self.seed_used_idx += 1
        elif self.elite_pool:
            anchor = self.elite_pool[0]['routes']
            partner = self._select_diverse_elite_partner(anchor)
            sol = deepcopy(partner) if partner is not None else deepcopy(anchor)
        else:
            sol = self._build_initial_solution_v6()

        sol = self._clean_redundant_stations(sol)
        if self.local_search_passes > 0:
            if self.allow_full_local_search:
                sol = self._local_search(sol, max_passes=1)
            else:
                sol = self._local_search_light(sol, max_passes=1)
        cost, bd = self._evaluate(sol, strict=True, return_breakdown=True)
        self.d_weights[:] = 1.0
        self.r_weights[:] = 1.0
        self.d_total_count[:] = 0
        self.r_total_count[:] = 0
        for history in self.d_score_history:
            history.clear()
        for history in self.r_score_history:
            history.clear()
        return sol, cost, bd

    # =========================================================================
    # Destroy 算子
    # =========================================================================

    def _simulate_route_records(self, k: int, route: List[int]) -> List[Dict]:
        cfg = self.cfg
        max_battery = float(cfg['MAX_BATTERY'])
        charge_rate = float(cfg.get('CHARGE_RATE', 1.0))
        p_hov = float(cfg.get('P_HOV', 0.0))
        charge_t = 0.5 * max_battery / max(charge_rate, 1e-6)

        t = 0.0
        battery = float(self.env.uav_battery[k])
        prev_type = 'uav'
        prev_idx = k
        records = []

        for pos, action in enumerate(route):
            action = int(action)
            record = {
                'k': k,
                'pos': pos,
                'action': action,
                'arrival': t,
                'battery_before': battery,
                'battery_after': battery,
                'tw_pen': 0.0,
                'unreachable': False,
            }

            if 0 <= action < self.N:
                key1 = (prev_type, prev_idx, 'task_entry', action)
                key2 = ('task_entry', action, 'task_exit', action)
                if key1 not in self.T or key2 not in self.T:
                    record['unreachable'] = True
                    records.append(record)
                    continue
                ft1, e1 = self.T[key1]
                ft2, e2 = self.T[key2]
                if not np.isfinite(ft1) or not np.isfinite(ft2):
                    record['unreachable'] = True
                    records.append(record)
                    continue

                srv = float(self.env.tasks_info[action, 6])
                tw_e = float(self.env.tasks_info[action, 7])
                tw_l = float(self.env.tasks_info[action, 8])
                priority = (
                    float(self.env.tasks_info[action, 10])
                    if self.env.tasks_info.shape[1] > 10 else 1.0
                )

                arrival = t + float(ft1)
                record['tw_pen'] = compute_tw_penalty(arrival, tw_e, tw_l, priority, cfg)
                battery -= float(e1) + float(e2) + srv * p_hov
                t = arrival + float(ft2) + srv
                record['arrival'] = arrival
                record['battery_after'] = battery
                prev_type = 'task_exit'
                prev_idx = action

            elif self.N <= action < self.N + self.M:
                station_idx = action - self.N
                key = (prev_type, prev_idx, 'station', station_idx)
                if key not in self.T:
                    record['unreachable'] = True
                    records.append(record)
                    continue
                ft, e = self.T[key]
                if not np.isfinite(ft):
                    record['unreachable'] = True
                    records.append(record)
                    continue
                battery -= float(e)
                t += float(ft) + charge_t
                battery = max_battery
                record['battery_after'] = battery
                prev_type = 'station'
                prev_idx = station_idx

            records.append(record)

        return records

    def _destroy_line_temporal_shaw(self, sol: List[List[int]], q: int):
        all_tasks = [int(a) for route in sol for a in route if 0 <= int(a) < self.N]
        if not all_tasks:
            return [list(route) for route in sol], []

        seed_tid = self._rng.choice(all_tasks)
        seed_entry = self.env.tasks_info[seed_tid, 0:3]
        seed_e = float(self.env.tasks_info[seed_tid, 7])
        seed_l = float(self.env.tasks_info[seed_tid, 8])
        seed_line = int(self.env.tasks_info[seed_tid, 9])
        seed_type = self._is_point_task(seed_tid)

        scored = []
        for tid in all_tasks:
            entry = self.env.tasks_info[tid, 0:3]
            dist = float(np.linalg.norm(seed_entry - entry))
            tw_diff = abs(seed_e - float(self.env.tasks_info[tid, 7]))
            tw_diff += abs(seed_l - float(self.env.tasks_info[tid, 8]))
            line_diff = 0.0 if int(self.env.tasks_info[tid, 9]) == seed_line else 1.0
            type_diff = 0.0 if self._is_point_task(tid) == seed_type else 1.0
            rel = 0.001 * dist + 0.0005 * tw_diff + 5.0 * line_diff + 1.0 * type_diff
            scored.append((rel, int(tid)))

        scored.sort(key=lambda item: item[0])
        pool = [tid for _, tid in scored]
        removed = []
        q = min(q, len(pool))
        while len(removed) < q and pool:
            idx = min(int((self._rng.random() ** 3) * len(pool)), len(pool) - 1)
            removed.append(pool.pop(idx))
        return self._remove_task_ids(sol, removed)

    def _destroy_energy_charge_block(self, sol: List[List[int]], q: int):
        candidates = []
        low_th = float(self.cfg.get('LOW_BATTERY_TH', 50.0))
        for k in range(self.K):
            for record in self._simulate_route_records(k, sol[k]):
                action = int(record['action'])
                if not (0 <= action < self.N):
                    continue
                stress = max(0.0, low_th - float(record['battery_after']))
                if record.get('unreachable'):
                    stress += self.infeas_penalty
                stress += float(record.get('tw_pen', 0.0))
                candidates.append((stress, k, int(record['pos'])))

        if not candidates:
            return [list(route) for route in sol], []

        candidates.sort(key=lambda item: -item[0])
        _, k, pos = candidates[0]
        route = sol[k]
        radius = max(2, q // 2)
        tids = []

        for idx in range(max(0, pos - radius), min(len(route), pos + radius + 1)):
            action = int(route[idx])
            if 0 <= action < self.N and action not in tids:
                tids.append(action)

        delta = radius + 1
        while len(tids) < q and (pos - delta >= 0 or pos + delta < len(route)):
            for idx in (pos - delta, pos + delta):
                if 0 <= idx < len(route):
                    action = int(route[idx])
                    if 0 <= action < self.N and action not in tids:
                        tids.append(action)
                        if len(tids) >= q:
                            break
            delta += 1

        return self._remove_task_ids(sol, tids[:q])

    def _destroy_critical_tw_bottleneck(self, sol: List[List[int]], q: int):
        scored = []
        for k in range(self.K):
            for record in self._simulate_route_records(k, sol[k]):
                tid = int(record['action'])
                if not (0 <= tid < self.N):
                    continue
                priority = (
                    float(self.env.tasks_info[tid, 10])
                    if self.env.tasks_info.shape[1] > 10 else 1.0
                )
                score = float(record.get('tw_pen', 0.0)) + 0.1 * priority
                if record.get('unreachable'):
                    score += self.infeas_penalty
                scored.append((score, k, int(record['pos']), tid))

        if not scored:
            return [list(route) for route in sol], []

        scored.sort(key=lambda item: -item[0])
        _, seed_k, seed_pos, seed_tid = scored[0]
        seed_line = int(self.env.tasks_info[seed_tid, 9])
        seed_e = float(self.env.tasks_info[seed_tid, 7])
        seed_l = float(self.env.tasks_info[seed_tid, 8])

        tids = []
        route = sol[seed_k]
        radius = max(2, q // 2)
        for idx in range(max(0, seed_pos - radius), min(len(route), seed_pos + radius + 1)):
            action = int(route[idx])
            if 0 <= action < self.N and action not in tids:
                tids.append(action)

        for route in sol:
            for action in route:
                action = int(action)
                if not (0 <= action < self.N):
                    continue
                line = int(self.env.tasks_info[action, 9])
                tw_e = float(self.env.tasks_info[action, 7])
                tw_l = float(self.env.tasks_info[action, 8])
                overlap = not (tw_l < seed_e or tw_e > seed_l)
                if line == seed_line and overlap and action not in tids:
                    tids.append(action)

        if len(tids) > q:
            self._rng.shuffle(tids)
            tids = tids[:q]
        return self._remove_task_ids(sol, tids)

    def _destroy_slack_critical_block(self, sol: List[List[int]], q: int):
        candidates = []
        for k in range(self.K):
            for record in self._simulate_route_records(k, sol[k]):
                tid = int(record['action'])
                if not (0 <= tid < self.N):
                    continue
                tw_l = float(self.env.tasks_info[tid, 8])
                arrival = float(record.get('arrival', 0.0))
                slack = tw_l - arrival
                score = float(record.get('tw_pen', 0.0)) + max(0.0, -slack) + 0.01 * max(0.0, 120.0 - slack)
                if record.get('unreachable'):
                    score += self.infeas_penalty
                candidates.append((score, k, int(record['pos'])))

        if not candidates:
            return self._destroy_critical_tw_bottleneck(sol, q)

        candidates.sort(key=lambda item: -item[0])
        _, k, pos = candidates[0]
        route = sol[k]
        radius = max(2, q // 2)
        tids = []
        for idx in range(max(0, pos - radius), min(len(route), pos + radius + 1)):
            action = int(route[idx])
            if 0 <= action < self.N and action not in tids:
                tids.append(action)
        return self._remove_task_ids(sol, tids[:q])

    def _destroy_workload_balance_removal(self, sol: List[List[int]], q: int):
        _, breakdown = self._foj_feasible(sol, return_breakdown=True)
        longest_k = self._longest_route_idx_from_breakdown(breakdown)
        route = sol[longest_k]
        task_positions = [idx for idx, action in enumerate(route) if 0 <= int(action) < self.N]
        tids = []
        for idx in reversed(task_positions):
            action = int(route[idx])
            if action not in tids:
                tids.append(action)
            if len(tids) >= q:
                break
        if not tids:
            return self._destroy_random(sol, q)
        return self._remove_task_ids(sol, tids[:q])

    def _destroy_tail_critical_removal(self, sol: List[List[int]], q: int):
        _, breakdown = self._foj_feasible(sol, return_breakdown=True)
        longest_k = self._longest_route_idx_from_breakdown(breakdown)
        route = sol[longest_k]
        task_positions = [idx for idx, action in enumerate(route) if 0 <= int(action) < self.N]
        if not task_positions:
            return self._destroy_random(sol, q)

        take = min(max(2, q), len(task_positions))
        tail_positions = task_positions[-take:]
        tids = []
        for idx in tail_positions:
            action = int(route[idx])
            if action not in tids:
                tids.append(action)
        if not tids:
            return self._destroy_random(sol, q)
        return self._remove_task_ids(sol, tids[:q])

    def _destroy_station_detour_removal(self, sol: List[List[int]], q: int):
        station_scores = []
        for k in range(self.K):
            route = sol[k]
            for pos, action in enumerate(route):
                action = int(action)
                if not (self.N <= action < self.N + self.M):
                    continue
                detour = self._gap_station_detour(route, pos, k)
                station_scores.append((detour, k, pos))

        if not station_scores:
            return self._destroy_energy_charge_block(sol, q)

        station_scores.sort(key=lambda item: -item[0])
        _, k, pos = station_scores[0]
        route = sol[k]
        tids = []
        for idx in range(max(0, pos - 2), min(len(route), pos + 3)):
            action = int(route[idx])
            if 0 <= action < self.N and action not in tids:
                tids.append(action)
        if not tids:
            return self._destroy_random(sol, q)
        while len(tids) < q:
            expanded = False
            for step in range(3, len(route) + 1):
                for idx in (pos - step, pos + step):
                    if 0 <= idx < len(route):
                        action = int(route[idx])
                        if 0 <= action < self.N and action not in tids:
                            tids.append(action)
                            expanded = True
                            if len(tids) >= q:
                                break
                if len(tids) >= q:
                    break
            if not expanded:
                break
        return self._remove_task_ids(sol, tids[:q])

    def _destroy_station_energy_block(self, sol: List[List[int]], q: int):
        _, breakdown = self._foj_feasible(sol, return_breakdown=True)
        if float(breakdown.get('foj_energy_penalty', 0.0)) > 1e-9:
            return self._destroy_energy_charge_block(sol, q)
        return self._destroy_station_detour_removal(sol, q)

    def _estimate_insertion_path_cost(self, k: int, route: List[int], tid: int) -> float:
        if not route:
            ft, _ = self.T.get(('uav', k, 'task_entry', tid), (float('inf'), 0.0))
            return float(ft) if np.isfinite(ft) else 1000.0
        prev_node = self._action_as_prev_node(k, route[-1])
        ft, _ = self._travel(prev_node, ('task_entry', tid))
        return float(ft) if np.isfinite(ft) else 1000.0

    def _destroy_pareto_workload(self, sol: List[List[int]], q: int):
        _, breakdown = self._foj_feasible(sol, return_breakdown=True)
        longest_k = self._longest_route_idx_from_breakdown(breakdown)
        route = sol[longest_k]
        proxy = [float(x) for x in breakdown.get('route_time_proxy', [])]
        if not route or not proxy:
            return self._destroy_random(sol, q)
        ordered_routes = sorted(range(self.K), key=lambda kk: -proxy[kk])
        target_k = ordered_routes[1] if len(ordered_routes) > 1 else longest_k

        scored = []
        for action in route:
            tid = int(action)
            if not (0 <= tid < self.N):
                continue
            ft_task, _ = self.T.get(('task_entry', tid, 'task_exit', tid), (0.0, 0.0))
            srv = float(self.env.tasks_info[tid, 6])
            tail_save = (float(ft_task) if np.isfinite(ft_task) else 0.0) + srv
            path_loss = self._estimate_insertion_path_cost(target_k, sol[target_k], tid)
            score = self.tail_align_weight * tail_save - 0.7 * path_loss
            scored.append((-score, tid))
        if not scored:
            return self._destroy_random(sol, q)
        scored.sort()
        tids = list(dict.fromkeys(tid for _, tid in scored))[:q]
        return self._remove_task_ids(sol, tids)

    def _destroy_tail_path_aware(self, sol: List[List[int]], q: int):
        _, breakdown = self._foj_feasible(sol, return_breakdown=True)
        longest_k = self._longest_route_idx_from_breakdown(breakdown)
        route = sol[longest_k]
        task_positions = [idx for idx, action in enumerate(route) if 0 <= int(action) < self.N]
        if not task_positions:
            return self._destroy_random(sol, q)
        proxy = [float(x) for x in breakdown.get('route_time_proxy', [])]
        target_k = min(range(self.K), key=lambda kk: proxy[kk]) if proxy else 0

        scored = []
        for pos in task_positions:
            tid = int(route[pos])
            tail_marginal = 100.0 * pos / max(len(route), 1)
            path_loss = self._estimate_insertion_path_cost(target_k, sol[target_k], tid)
            score = self.tail_align_weight * tail_marginal - 0.5 * path_loss
            scored.append((-score, tid))
        scored.sort()
        tids = list(dict.fromkeys(tid for _, tid in scored))[:q]
        return self._remove_task_ids(sol, tids)

    def _destroy_station_path_saving(self, sol: List[List[int]], q: int):
        candidates = []
        for k in range(self.K):
            route = sol[k]
            for pos, action in enumerate(route):
                action = int(action)
                if not (self.N <= action < self.N + self.M):
                    continue
                detour = self._gap_station_detour(route, pos, k)
                for idx in range(max(0, pos - 2), min(len(route), pos + 3)):
                    tid = int(route[idx])
                    if 0 <= tid < self.N:
                        candidates.append((detour, tid))
        if not candidates:
            return self._destroy_random(sol, q)
        candidates.sort(key=lambda item: -item[0])
        tids = []
        for _, tid in candidates:
            if tid not in tids:
                tids.append(tid)
            if len(tids) >= q:
                break
        return self._remove_task_ids(sol, tids)

    def _destroy_large_pulse(self, sol: List[List[int]], q: int):
        all_tasks = [int(action) for route in sol for action in route if 0 <= int(action) < self.N]
        if not all_tasks:
            return [list(route) for route in sol], []
        target_q = min(len(all_tasks), max(q, int(self.large_pulse_frac * self.N)))
        if self._rng.random() < 0.4:
            seed_tid = self._rng.choice(all_tasks)
            seed_xy = self.env.tasks_info[seed_tid, 0:3]
            chosen = sorted(
                all_tasks,
                key=lambda tid: float(np.linalg.norm(self.env.tasks_info[tid, 0:3] - seed_xy)),
            )[:target_q]
        else:
            chosen = self._rng.sample(all_tasks, target_q)
        return self._remove_task_ids(sol, chosen)

    def _destroy_random_route(self, sol: List[List[int]], q: int):
        _, breakdown = self._foj_feasible(sol, return_breakdown=True)
        longest_k = self._longest_route_idx_from_breakdown(breakdown)
        tids = [int(action) for action in sol[longest_k] if 0 <= int(action) < self.N]
        if not tids:
            return self._destroy_random(sol, q)
        cap = min(len(tids), max(q, int(self.N * 0.5)))
        return self._remove_task_ids(sol, tids[-cap:])

    def _destroy_makespan_balance(self, sol: List[List[int]], q: int):
        _, breakdown = self._foj_feasible(sol, return_breakdown=True)
        proxy = [float(x) for x in breakdown.get('route_time_proxy', [])]
        if not proxy:
            return self._destroy_random(sol, q)

        routes_by_length = sorted(range(self.K), key=lambda kk: -proxy[kk])
        tids = []
        primary_target = min(q, int(q * 0.6) + 1)

        for k in routes_by_length:
            for action in reversed(sol[k]):
                tid = int(action)
                if 0 <= tid < self.N and tid not in tids:
                    tids.append(tid)
                    if len(tids) >= primary_target:
                        break
            if len(tids) >= primary_target:
                break

        if len(tids) < q:
            for k in routes_by_length[1:]:
                for action in reversed(sol[k]):
                    tid = int(action)
                    if 0 <= tid < self.N and tid not in tids:
                        tids.append(tid)
                        if len(tids) >= q:
                            break
                if len(tids) >= q:
                    break

        if not tids:
            return self._destroy_random(sol, q)
        return self._remove_task_ids(sol, tids[:q])

    def _destroy_controlled_split(self, sol: List[List[int]], q: int):
        _, breakdown = self._foj_feasible(sol, return_breakdown=True)
        longest_k = self._longest_route_idx_from_breakdown(breakdown)
        route = sol[longest_k]
        task_positions = [
            idx for idx, action in enumerate(route)
            if 0 <= int(action) < self.N
        ]
        if len(task_positions) < 2:
            return self._destroy_makespan_balance(sol, q)

        block_len = min(
            len(task_positions),
            max(
                q,
                self._rng.randint(
                    max(2, self.controlled_split_min),
                    max(self.controlled_split_min, self.controlled_split_max),
                ),
            ),
        )
        block_len = max(1, block_len)
        max_start = max(0, len(task_positions) - block_len)
        tail_bias_start = max(0, len(task_positions) // 2 - 1)
        start_idx = self._rng.randint(tail_bias_start, max_start) if max_start >= tail_bias_start else max_start
        chosen_positions = task_positions[start_idx:start_idx + block_len]
        tids = [int(route[pos]) for pos in chosen_positions]
        return self._remove_task_ids(sol, tids)

    # =========================================================================
    # Legacy destroy 算子
    # =========================================================================

    def _destroy_random(self, sol: List[List[int]], q: int):
        new = [list(route) for route in sol]
        all_tasks = []
        for k in range(self.K):
            for pos, action in enumerate(new[k]):
                if 0 <= int(action) < self.N:
                    all_tasks.append((k, pos))

        if not all_tasks:
            return new, []

        q = min(q, len(all_tasks))
        chosen = self._rng.sample(all_tasks, q)
        chosen.sort(key=lambda item: (item[0], -item[1]))
        removed = []
        for k, pos in sorted(chosen, key=lambda item: -item[1]):
            removed.append(int(new[k][pos]))
            del new[k][pos]
        return new, removed

    def _destroy_worst(self, sol: List[List[int]], q: int):
        new = [list(route) for route in sol]
        base_cost = self._evaluate(new)
        savings = []
        for k in range(self.K):
            for pos, action in enumerate(list(new[k])):
                if not (0 <= int(action) < self.N):
                    continue
                tid = int(action)
                tmp = new[k].pop(pos)
                cost_after = self._evaluate(new)
                new[k].insert(pos, tmp)
                savings.append((base_cost - cost_after, k, pos, tid))

        if not savings:
            return new, []

        savings.sort(key=lambda item: -item[0])
        q = min(q, len(savings))
        cand_pool = savings[: max(2 * q, q + 3)]
        chosen = self._rng.sample(cand_pool, min(q, len(cand_pool)))
        removed = []
        for _, _, _, tid in chosen:
            for k in range(self.K):
                if tid in new[k]:
                    new[k].remove(tid)
                    removed.append(tid)
                    break
        return new, removed

    def _destroy_related(self, sol: List[List[int]], q: int):
        new = [list(route) for route in sol]
        all_task_ids = [int(a) for route in new for a in route if 0 <= int(a) < self.N]
        if not all_task_ids:
            return new, []

        seed_tid = self._rng.choice(all_task_ids)

        def relatedness(a: int, b: int) -> float:
            ent_a = self.env.tasks_info[a, 0:3]
            ent_b = self.env.tasks_info[b, 0:3]
            dist = float(np.linalg.norm(ent_a - ent_b))
            tw_diff = abs(float(self.env.tasks_info[a, 7]) - float(self.env.tasks_info[b, 7]))
            tw_diff += abs(float(self.env.tasks_info[a, 8]) - float(self.env.tasks_info[b, 8]))
            line_a = float(self.env.tasks_info[a, 9])
            line_b = float(self.env.tasks_info[b, 9])
            line_diff = 0.0 if line_a == line_b else 1.0
            return 0.001 * dist + 0.5 * line_diff + 0.0005 * tw_diff

        scored = [(relatedness(seed_tid, tid), tid) for tid in all_task_ids]
        scored.sort(key=lambda item: item[0])
        q = min(q, len(scored))
        pool = [tid for _, tid in scored]
        removed = []
        while len(removed) < q and pool:
            idx = min(int((self._rng.random() ** 4) * len(pool)), len(pool) - 1)
            removed.append(pool.pop(idx))

        return self._remove_task_ids(sol, removed)

    # =========================================================================
    # Repair 算子
    # =========================================================================

    def _repair_regret_balanced(self, sol: List[List[int]], removed: List[int]) -> List[List[int]]:
        new = [list(route) for route in sol]
        unassigned = list(dict.fromkeys(self._filter_reachable_tids(removed)))
        regret_k = max(2, self.regret_k)

        while unassigned:
            best_choice = None
            best_regret = -float('inf')
            _, current_bd = self._foj_feasible(new, return_breakdown=True)
            route_proxy = [float(x) for x in current_bd.get('route_time_proxy', [0.0] * self.K)]
            if len(route_proxy) < self.K:
                route_proxy = route_proxy + [0.0] * (self.K - len(route_proxy))
            max_proxy = max(route_proxy + [1.0])
            prefix_states_by_route = [
                self._route_prefix_states(k, new[k]) for k in range(self.K)
            ]

            for tid in unassigned:
                candidates = []
                for k in range(self.K):
                    route_load_penalty = 0.50 * route_proxy[k] / max(max_proxy, 1.0)
                    for pos in range(len(new[k]) + 1):
                        for seq in self._generate_insert_sequences(k, new[k], pos, tid):
                            trial = [list(r) for r in new]
                            for off, action in enumerate(seq):
                                trial[k].insert(pos + off, int(action))
                            trial = self._clean_redundant_stations(trial)
                            late_risk = self._insertion_late_risk(
                                k,
                                new[k],
                                pos,
                                tid,
                                prefix_states_by_route[k],
                            )
                            cost = (
                                self._evaluate(trial)
                                + route_load_penalty
                                + self.search_late_risk_weight * late_risk
                            )
                            blocked = self._candidate_blocked_by_no_return(tid, k)
                            candidates.append((cost, k, pos, seq, blocked))
                if not candidates:
                    continue
                allowed = [item for item in candidates if not item[4]]
                if allowed:
                    candidates = allowed
                candidates.sort(key=lambda item: item[0])
                best = candidates[0][0]
                regret = 0.0
                for idx in range(1, min(regret_k, len(candidates))):
                    regret += candidates[idx][0] - best
                priority = (
                    float(self.env.tasks_info[tid, 10])
                    if self.env.tasks_info.shape[1] > 10 else 1.0
                )
                span = max(float(self.env.tasks_info[tid, 8] - self.env.tasks_info[tid, 7]), 1e-6)
                regret += 0.2 * priority / span
                if regret > best_regret:
                    best_regret = regret
                    best_choice = (tid, candidates[0])

            if best_choice is None:
                unassigned.pop(0)
                continue

            tid, candidate = best_choice
            _, k, pos, seq, _ = candidate
            for off, action in enumerate(seq):
                new[k].insert(pos + off, int(action))
            new = self._clean_redundant_stations(new)
            unassigned.remove(tid)
        return new

    def _repair_resource_regret(self, sol: List[List[int]], removed: List[int]) -> List[List[int]]:
        new = [list(route) for route in sol]
        unassigned = list(dict.fromkeys(self._filter_reachable_tids(removed)))

        while unassigned:
            best_choice = None
            best_regret = -float('inf')
            _, current_bd = self._foj_feasible(new, return_breakdown=True)
            current_longest_k = self._longest_route_idx_from_breakdown(current_bd)
            prefix_states_by_route = [
                self._route_prefix_states(k, new[k]) for k in range(self.K)
            ]

            for tid in unassigned:
                candidates = []
                for k in range(self.K):
                    route = new[k]
                    for pos in range(len(route) + 1):
                        for seq in self._generate_insert_sequences(k, route, pos, tid):
                            trial = [list(r) for r in new]
                            for off, action in enumerate(seq):
                                trial[k].insert(pos + off, int(action))
                            trial = self._clean_redundant_stations(trial)
                            cost = self._evaluate(trial)
                            if self.K > 1 and k == current_longest_k:
                                cost += self.longest_route_insert_penalty * self._task_duration_proxy(tid)
                            late_risk = self._insertion_late_risk(
                                k,
                                route,
                                pos,
                                tid,
                                prefix_states_by_route[k],
                            )
                            cost += self.search_late_risk_weight * late_risk
                            blocked = self._candidate_blocked_by_no_return(tid, k)
                            candidates.append((cost, k, pos, seq, blocked))

                if not candidates:
                    continue
                allowed = [item for item in candidates if not item[4]]
                if allowed:
                    candidates = allowed

                candidates.sort(key=lambda item: item[0])
                best = candidates[0][0]
                regret = 0.0
                for idx in range(1, min(self.regret_k, len(candidates))):
                    regret += candidates[idx][0] - best

                priority = (
                    float(self.env.tasks_info[tid, 10])
                    if self.env.tasks_info.shape[1] > 10 else 1.0
                )
                span = max(
                    float(self.env.tasks_info[tid, 8] - self.env.tasks_info[tid, 7]),
                    1e-6,
                )
                regret += 0.1 * priority / span

                if regret > best_regret:
                    best_regret = regret
                    best_choice = (tid, candidates[0])

            if best_choice is None:
                unassigned.pop(0)
                continue

            tid, candidate = best_choice
            _, k, pos, seq, _ = candidate
            for off, action in enumerate(seq):
                new[k].insert(pos + off, int(action))
            new = self._clean_redundant_stations(new)
            unassigned.remove(tid)

        return new

    def _repair_station_aware_greedy(self, sol: List[List[int]], removed: List[int]) -> List[List[int]]:
        new = [list(route) for route in sol]
        unassigned = list(dict.fromkeys(self._filter_reachable_tids(removed)))
        if not unassigned:
            return new

        def urgency_key(tid: int):
            priority = float(self.env.tasks_info[tid, 10]) if self.env.tasks_info.shape[1] > 10 else 1.0
            span = max(float(self.env.tasks_info[tid, 8] - self.env.tasks_info[tid, 7]), 1e-6)
            return (-priority / span, float(self.env.tasks_info[tid, 8]))

        for tid in sorted(unassigned, key=urgency_key):
            _, current_bd = self._foj_feasible(new, return_breakdown=True)
            current_longest_k = self._longest_route_idx_from_breakdown(current_bd)
            prefix_states_by_route = [
                self._route_prefix_states(k, new[k]) for k in range(self.K)
            ]
            candidates = []
            for k in range(self.K):
                route = new[k]
                for pos in range(len(route) + 1):
                    for seq in self._generate_insert_sequences(k, route, pos, tid):
                        trial = [list(r) for r in new]
                        for off, action in enumerate(seq):
                            trial[k].insert(pos + off, int(action))
                        trial = self._clean_redundant_stations(trial)
                        cost = self._evaluate(trial)
                        if self.K > 1 and k == current_longest_k:
                            cost += self.longest_route_insert_penalty * self._task_duration_proxy(tid)
                        late_risk = self._insertion_late_risk(
                            k,
                            route,
                            pos,
                            tid,
                            prefix_states_by_route[k],
                        )
                        cost += self.search_late_risk_weight * late_risk
                        blocked = self._candidate_blocked_by_no_return(tid, k)
                        candidates.append((cost, trial, blocked))
            if not candidates:
                continue
            else:
                allowed = [item for item in candidates if not item[2]]
                if allowed:
                    candidates = allowed
                candidates.sort(key=lambda item: item[0])
                new = candidates[0][1]
        return self._clean_redundant_stations(new)

    def _line_order_key(self, tid: int):
        line = int(self.env.tasks_info[tid, 9])
        entry = self.env.tasks_info[tid, 0:3]
        return (line, float(entry[0] + entry[1]))

    def _repair_corridor_block(self, sol: List[List[int]], removed: List[int]) -> List[List[int]]:
        new = [list(route) for route in sol]
        removed = list(dict.fromkeys(self._filter_reachable_tids(removed)))
        if not removed:
            return new

        groups: Dict[int, List[int]] = {}
        for tid in removed:
            line = int(self.env.tasks_info[tid, 9])
            groups.setdefault(line, []).append(tid)

        line_blocks = sorted(groups.values(), key=len, reverse=True)
        for block in line_blocks:
            block_fwd = sorted(block, key=self._line_order_key)
            block_rev = list(reversed(block_fwd))
            block_tw = sorted(block, key=lambda tid: float(self.env.tasks_info[tid, 8]))
            candidates_blocks = [block_fwd, block_rev, block_tw]

            best_trial = None
            best_cost = float('inf')
            for block_seq in candidates_blocks:
                for k in range(self.K):
                    for pos in range(len(new[k]) + 1):
                        trial = [list(route) for route in new]
                        for off, tid in enumerate(block_seq):
                            trial[k].insert(pos + off, int(tid))
                        trial = self._clean_redundant_stations(trial)
                        cost = self._evaluate(trial)
                        if cost < best_cost:
                            best_cost = cost
                            best_trial = trial

                if self.N <= 30 and len(block_seq) >= 4:
                    for cut in range(1, len(block_seq)):
                        left = block_seq[:cut]
                        right = block_seq[cut:]
                        for k1 in range(self.K):
                            for k2 in range(self.K):
                                if k1 == k2:
                                    continue
                                for p1 in range(len(new[k1]) + 1):
                                    for p2 in range(len(new[k2]) + 1):
                                        trial = [list(route) for route in new]
                                        for off, tid in enumerate(left):
                                            trial[k1].insert(p1 + off, int(tid))
                                        for off, tid in enumerate(right):
                                            trial[k2].insert(p2 + off, int(tid))
                                        trial = self._clean_redundant_stations(trial)
                                        cost = self._evaluate(trial)
                                        if cost < best_cost:
                                            best_cost = cost
                                            best_trial = trial

            if best_trial is not None:
                new = best_trial
            else:
                new = self._repair_resource_regret(new, block)

        return new

    def _build_micro_milp_gap_model(self, routes: List[List[int]], removed: List[int]):
        if gp is None or GRB is None:
            return None
        removed = [int(tid) for tid in removed if 0 <= int(tid) < self.N]
        if not removed or len(removed) > self.exact_max_q:
            return None

        gap_contexts = self._gap_contexts(routes)
        candidate_gap_ids = set()
        task_gap_scores = {}
        for tid in removed:
            scored = []
            for gap in gap_contexts:
                score = self._approx_gap_score(gap, tid)
                if np.isfinite(score):
                    scored.append((score, gap['gap_id']))
            if not scored:
                return None
            scored.sort(key=lambda item: item[0])
            top = scored[: max(1, self.micro_milp_gap_cand)]
            task_gap_scores[tid] = {gap_id: score for score, gap_id in top}
            candidate_gap_ids.update(gap_id for _, gap_id in top)

        gap_by_id = {gap['gap_id']: gap for gap in gap_contexts if gap['gap_id'] in candidate_gap_ids}
        if not gap_by_id:
            return None

        dur = {}
        tw_e = {}
        tw_l = {}
        prio = {}
        for tid in removed:
            key = ('task_entry', tid, 'task_exit', tid)
            if key not in self.T:
                return None
            ft2, _ = self.T[key]
            if not np.isfinite(ft2):
                return None
            srv = float(self.env.tasks_info[tid, 6])
            dur[tid] = float(ft2) + srv
            tw_e[tid] = float(self.env.tasks_info[tid, 7])
            tw_l[tid] = float(self.env.tasks_info[tid, 8])
            prio[tid] = float(self.env.tasks_info[tid, 10]) if self.env.tasks_info.shape[1] > 10 else 1.0

        start_time = {}
        start_arc = {}
        end_arc = {}
        trans_arc = {}
        for gap_id, gap in gap_by_id.items():
            start_time[gap_id] = float(gap['start_time'])
            for tid in removed:
                ft_start, _ = self._travel(gap['start_node'], ('task_entry', tid))
                if not np.isfinite(ft_start):
                    continue
                start_arc[(gap_id, tid)] = float(ft_start)
                next_action = gap['next_action']
                if next_action is None:
                    end_arc[(tid, gap_id)] = 0.0
                else:
                    next_node = self._action_as_next_node(next_action)
                    ft_end, _ = self._travel(('task_exit', tid), next_node)
                    if np.isfinite(ft_end):
                        end_arc[(tid, gap_id)] = float(ft_end)
            for i in removed:
                for j in removed:
                    if i == j:
                        continue
                    ft_ij, _ = self._travel(('task_exit', i), ('task_entry', j))
                    if np.isfinite(ft_ij):
                        trans_arc[(i, j)] = float(ft_ij)

        if not start_arc:
            return None

        return {
            'gaps': gap_by_id,
            'removed': removed,
            'dur': dur,
            'tw_e': tw_e,
            'tw_l': tw_l,
            'prio': prio,
            'start_time': start_time,
            'start_arc': start_arc,
            'end_arc': end_arc,
            'trans_arc': trans_arc,
        }

    def _repair_micro_milp_fragment(self, sol: List[List[int]], removed: List[int]) -> List[List[int]]:
        removed = list(dict.fromkeys(int(tid) for tid in removed if 0 <= int(tid) < self.N))
        if not removed:
            return [list(route) for route in sol]
        if gp is None or GRB is None or self.micro_milp_time_limit <= 0.0:
            return self._repair_exact_fragment(sol, removed)
        if len(removed) > self.exact_max_q or self.exact_max_q <= 0:
            return self._repair_resource_regret(sol, removed)

        model_data = self._build_micro_milp_gap_model(sol, removed)
        if model_data is None:
            return self._repair_exact_fragment(sol, removed)

        gaps = model_data['gaps']
        removed = model_data['removed']
        dur = model_data['dur']
        tw_e = model_data['tw_e']
        tw_l = model_data['tw_l']
        prio = model_data['prio']
        start_time = model_data['start_time']
        start_arc = model_data['start_arc']
        end_arc = model_data['end_arc']
        trans_arc = model_data['trans_arc']

        try:
            model = gp.Model('alns_micro_fragment')
            model.Params.OutputFlag = 0
            model.Params.TimeLimit = float(self.micro_milp_time_limit)
            model.Params.MIPGap = 0.0

            y = model.addVars(
                [(gap_id, tid) for gap_id in gaps for tid in removed if (gap_id, tid) in start_arc],
                vtype=GRB.BINARY,
                name='y',
            )
            s = model.addVars(list(start_arc.keys()), vtype=GRB.BINARY, name='s')
            e = model.addVars(list(end_arc.keys()), vtype=GRB.BINARY, name='e')
            x = model.addVars(
                [(gap_id, i, j) for gap_id in gaps for i in removed for j in removed
                 if i != j and (i, j) in trans_arc and (gap_id, i) in y.keys() and (gap_id, j) in y.keys()],
                vtype=GRB.BINARY,
                name='x',
            )
            arr = model.addVars(removed, lb=0.0, name='arr')
            gap_finish = model.addVars(list(gaps.keys()), lb=0.0, name='gap_finish')
            z_tail = model.addVar(lb=0.0, name='z_tail')
            u = model.addVars(
                [(gap_id, tid) for gap_id in gaps for tid in removed if (gap_id, tid) in y.keys()],
                lb=0.0,
                ub=float(len(removed)),
                name='u',
            )
            late = model.addVars(removed, lb=0.0, ub=float(self.cfg.get('MAX_LATE_RATIO', 5.0)), name='late')
            early = model.addVars(removed, lb=0.0, ub=float(self.cfg.get('MAX_EARLY_RATIO', 2.0)), name='early')

            for tid in removed:
                model.addConstr(gp.quicksum(y[gap_id, tid] for gap_id in gaps if (gap_id, tid) in y.keys()) == 1)

            for gap_id in gaps:
                start_terms = [s[gap_id, tid] for tid in removed if (gap_id, tid) in s.keys()]
                end_terms = [e[tid, gap_id] for tid in removed if (tid, gap_id) in e.keys()]
                if start_terms:
                    model.addConstr(gp.quicksum(start_terms) <= 1)
                if end_terms:
                    model.addConstr(gp.quicksum(end_terms) <= 1)
                if start_terms and end_terms:
                    model.addConstr(gp.quicksum(start_terms) == gp.quicksum(end_terms))

            for gap_id in gaps:
                for tid in removed:
                    if (gap_id, tid) not in y.keys():
                        continue
                    incoming = []
                    outgoing = []
                    if (gap_id, tid) in s.keys():
                        incoming.append(s[gap_id, tid])
                    for prev in removed:
                        key = (gap_id, prev, tid)
                        if prev != tid and key in x.keys():
                            incoming.append(x[key])
                    if (tid, gap_id) in e.keys():
                        outgoing.append(e[tid, gap_id])
                    for nxt in removed:
                        key = (gap_id, tid, nxt)
                        if nxt != tid and key in x.keys():
                            outgoing.append(x[key])
                    model.addConstr(gp.quicksum(incoming) == y[gap_id, tid])
                    model.addConstr(gp.quicksum(outgoing) == y[gap_id, tid])

            big_m = max(1.0, float(self.cfg.get('MAX_EPISODE_TIME', 5000.0)) * 2.0)
            for gap_id in gaps:
                model.addConstr(gap_finish[gap_id] >= start_time[gap_id])
                for tid in removed:
                    if (gap_id, tid) not in s.keys():
                        continue
                    model.addConstr(
                        arr[tid] >= start_time[gap_id] + start_arc[(gap_id, tid)] - big_m * (1 - s[gap_id, tid])
                    )
                    model.addConstr(u[gap_id, tid] >= s[gap_id, tid])
                for i in removed:
                    for j in removed:
                        key = (gap_id, i, j)
                        if i == j or key not in x.keys():
                            continue
                        model.addConstr(
                            arr[j] >= arr[i] + dur[i] + trans_arc[(i, j)] - big_m * (1 - x[key])
                        )
                        model.addConstr(
                            u[gap_id, j] >= u[gap_id, i] + 1 - big_m * (1 - x[key])
                        )
                for tid in removed:
                    end_key = (tid, gap_id)
                    if end_key not in e.keys():
                        continue
                    model.addConstr(
                        gap_finish[gap_id] >= arr[tid] + dur[tid] + end_arc[end_key] - big_m * (1 - e[end_key])
                    )
                model.addConstr(z_tail >= gap_finish[gap_id])

            max_late = float(self.cfg.get('MAX_LATE_RATIO', 5.0))
            max_early = float(self.cfg.get('MAX_EARLY_RATIO', 2.0))
            w_early = float(self.cfg.get('W_EARLY_RATIO', 0.3))
            pen_late = abs(float(self.cfg.get('TASK_PENALTY_LATE', -5.0)))
            p_fly = float(self.cfg.get('P_FLY', 1.0))
            for tid in removed:
                span = max(tw_l[tid] - tw_e[tid], 1e-6)
                model.addConstr(late[tid] >= (arr[tid] - tw_l[tid]) / span)
                model.addConstr(early[tid] >= (tw_e[tid] - arr[tid]) / span)
                model.addConstr(late[tid] <= max_late)
                model.addConstr(early[tid] <= max_early)

            obj = gp.LinExpr()
            for key, var in s.items():
                obj += p_fly * start_arc[key] * var
            for key, var in x.items():
                _, i, j = key
                obj += p_fly * trans_arc[(i, j)] * var
            for key, var in e.items():
                obj += p_fly * end_arc[key] * var
            for tid in removed:
                obj += pen_late * prio[tid] * (late[tid] + w_early * early[tid])
            obj += float(self.micro_tail_lambda) * z_tail
            model.setObjective(obj, GRB.MINIMIZE)
            model.optimize()

            if model.SolCount <= 0:
                return self._repair_exact_fragment(sol, removed)

            gap_task_orders: Dict[int, List[int]] = {}
            for gap_id in gaps:
                first = None
                for tid in removed:
                    if (gap_id, tid) in s.keys() and s[gap_id, tid].X > 0.5:
                        first = tid
                        break
                if first is None:
                    continue
                order = [int(first)]
                cur = first
                while True:
                    nxt = None
                    for cand in removed:
                        key = (gap_id, cur, cand)
                        if cand != cur and key in x.keys() and x[key].X > 0.5:
                            nxt = cand
                            break
                    if nxt is None:
                        break
                    order.append(int(nxt))
                    cur = nxt
                gap_task_orders[gap_id] = order

            rebuilt = [list(route) for route in sol]
            grouped = sorted(
                gap_task_orders.items(),
                key=lambda item: (gaps[item[0]]['uav'], gaps[item[0]]['pos']),
            )
            offset_by_route = {k: 0 for k in range(self.K)}
            for gap_id, order in grouped:
                gap = dict(gaps[gap_id])
                gap['pos'] = int(gap['pos']) + offset_by_route[int(gap['uav'])]
                before_len = len(rebuilt[int(gap['uav'])])
                rebuilt = self._insert_task_at_gap(rebuilt, gap, order)
                after_len = len(rebuilt[int(gap['uav'])])
                offset_by_route[int(gap['uav'])] += after_len - before_len

            rebuilt = self._clean_redundant_stations(rebuilt)
            rebuilt = self._local_search(rebuilt, max_passes=max(1, self.local_search_passes // 2))
            fallback = self._repair_exact_fragment(sol, removed)
            if self._evaluate(rebuilt) < self._evaluate(fallback) - 1e-9:
                return rebuilt
            return fallback
        except Exception:
            return self._repair_exact_fragment(sol, removed)

    def _repair_exact_fragment(self, sol: List[List[int]], removed: List[int]) -> List[List[int]]:
        removed = list(dict.fromkeys(self._filter_reachable_tids(removed)))
        if not removed:
            return [list(route) for route in sol]
        if self.exact_max_q <= 0 or len(removed) > self.exact_max_q:
            return self._repair_resource_regret(sol, removed)

        init_cost = self._evaluate(sol)
        beams = [(init_cost, [list(route) for route in sol], removed)]

        while True:
            expanded = []
            all_done = True
            for cost, routes, remaining in beams:
                if not remaining:
                    expanded.append((cost, routes, remaining))
                    continue
                all_done = False
                for tid in remaining:
                    next_remaining = [item for item in remaining if item != tid]
                    for k in range(self.K):
                        route = routes[k]
                        for pos in range(len(route) + 1):
                            for seq in self._generate_insert_sequences(k, route, pos, tid):
                                trial = [list(r) for r in routes]
                                for off, action in enumerate(seq):
                                    trial[k].insert(pos + off, int(action))
                                trial = self._clean_redundant_stations(trial)
                                new_cost = self._evaluate(trial)
                                expanded.append((new_cost, trial, next_remaining))

            expanded.sort(key=lambda item: item[0])
            pruned = []
            seen = set()
            for item in expanded:
                sig = (self._route_signature(item[1]), tuple(sorted(item[2])))
                if sig in seen:
                    continue
                seen.add(sig)
                pruned.append(item)
                if len(pruned) >= self.beam_width:
                    break
            beams = pruned
            if all_done or not beams:
                break

        if not beams:
            return self._repair_resource_regret(sol, removed)
        return beams[0][1]

    # =========================================================================
    # XLarge bounded repair operators
    # =========================================================================

    def _repair_xlarge_greedy(self, sol: List[List[int]], removed: List[int]) -> List[List[int]]:
        current = [list(route) for route in sol]
        order = list(dict.fromkeys(self._filter_reachable_tids(removed)))
        self._rng.shuffle(order)
        for tid in order:
            if self._work_time_low(0.75):
                current = self._append_task_to_shortest_with_station(current, tid)
                continue
            candidates = self._xlarge_insertion_candidates(
                current,
                tid,
                exact_eval=self.xlarge_repair_exact_eval,
            )
            if candidates:
                current = candidates[0]['trial']
            else:
                current = self._append_task_to_shortest_with_station(current, tid)
        return self._clean_redundant_stations(current)

    def _repair_xlarge_regret2(self, sol: List[List[int]], removed: List[int]) -> List[List[int]]:
        return self._repair_xlarge_regret(sol, removed, regret_k=2, resource_bias=False)

    def _repair_xlarge_resource_regret(self, sol: List[List[int]], removed: List[int]) -> List[List[int]]:
        return self._repair_xlarge_regret(
            sol,
            removed,
            regret_k=max(2, self.regret_k),
            resource_bias=True,
        )

    def _repair_xlarge_regret(
        self,
        sol: List[List[int]],
        removed: List[int],
        regret_k: int,
        resource_bias: bool,
    ) -> List[List[int]]:
        current = [list(route) for route in sol]
        unassigned = list(dict.fromkeys(self._filter_reachable_tids(removed)))
        while unassigned:
            if self._work_time_low(0.75):
                for tid in list(unassigned):
                    current = self._append_task_to_shortest_with_station(current, tid)
                break
            best_choice = None
            best_regret = -float('inf')
            route_proxy = [0.0] * self.K
            max_proxy = 1.0
            if resource_bias:
                _, current_bd = self._foj_feasible(current, return_breakdown=True)
                route_proxy = [
                    float(x) for x in current_bd.get('route_time_proxy', [0.0] * self.K)
                ]
                if len(route_proxy) < self.K:
                    route_proxy.extend([0.0] * (self.K - len(route_proxy)))
                max_proxy = max(max(route_proxy), 1.0)

            scan = list(unassigned)
            if self.xlarge_fast_mode and self.xlarge_regret_scan_cap > 0:
                scan.sort(
                    key=lambda tid: (
                        float(self.env.tasks_info[tid, 8]),
                        -float(self.env.tasks_info[tid, 10])
                        if self.env.tasks_info.shape[1] > 10 else -1.0,
                        int(tid),
                    )
                )
                scan = scan[: max(1, self.xlarge_regret_scan_cap)]

            for tid in scan:
                if self._work_time_low(0.75):
                    break
                candidates = self._xlarge_insertion_candidates(
                    current,
                    tid,
                    exact_eval=self.xlarge_repair_exact_eval,
                )
                if not candidates:
                    continue
                scored = []
                for cand in candidates:
                    score = float(cand['cost'])
                    if resource_bias:
                        k = int(cand['uav'])
                        score += 0.02 * route_proxy[k] / max_proxy
                    scored.append((score, cand))
                scored.sort(key=lambda item: (item[0], item[1]['sort_key']))
                best_score = scored[0][0]
                regret = 0.0
                for idx in range(1, min(int(regret_k), len(scored))):
                    regret += scored[idx][0] - best_score
                priority = (
                    float(self.env.tasks_info[tid, 10])
                    if self.env.tasks_info.shape[1] > 10 else 1.0
                )
                span = max(
                    float(self.env.tasks_info[tid, 8] - self.env.tasks_info[tid, 7]),
                    1e-6,
                )
                regret += 0.1 * priority / span
                if regret > best_regret:
                    best_regret = regret
                    best_choice = (tid, scored[0][1])

            if best_choice is None:
                tid = unassigned.pop(0)
                current = self._append_task_to_shortest_with_station(current, tid)
                continue

            tid, chosen = best_choice
            current = chosen['trial']
            unassigned.remove(tid)
        return self._clean_redundant_stations(current)

    def _repair_xlarge_station_aware_greedy(
        self,
        sol: List[List[int]],
        removed: List[int],
    ) -> List[List[int]]:
        current = [list(route) for route in sol]
        order = list(dict.fromkeys(self._filter_reachable_tids(removed)))

        def urgency_key(tid: int):
            priority = (
                float(self.env.tasks_info[tid, 10])
                if self.env.tasks_info.shape[1] > 10 else 1.0
            )
            span = max(float(self.env.tasks_info[tid, 8] - self.env.tasks_info[tid, 7]), 1e-6)
            return (-priority / span, float(self.env.tasks_info[tid, 8]))

        for tid in sorted(order, key=urgency_key):
            if self._work_time_low(0.75):
                current = self._append_task_to_shortest_with_station(current, tid)
                continue
            candidates = self._xlarge_insertion_candidates(
                current,
                tid,
                exact_eval=self.xlarge_repair_exact_eval,
            )
            if candidates:
                candidates.sort(
                    key=lambda cand: (
                        0 if any(self.N <= int(action) < self.N + self.M for action in cand['seq']) else 1,
                        cand['sort_key'],
                    )
                )
                current = candidates[0]['trial']
            else:
                current = self._append_task_to_shortest_with_station(current, tid)
        return self._clean_redundant_stations(current)

    def _repair_xlarge_random_insertion(
        self,
        sol: List[List[int]],
        removed: List[int],
    ) -> List[List[int]]:
        current = [list(route) for route in sol]
        order = list(dict.fromkeys(self._filter_reachable_tids(removed)))
        self._rng.shuffle(order)
        for tid in order:
            if self._work_time_low(0.75):
                current = self._append_task_to_shortest_with_station(current, tid)
                continue
            candidates = self._xlarge_insertion_candidates(
                current,
                tid,
                max_gap_candidates=self.xlarge_random_insert_gap_cand,
                exact_eval=self.xlarge_repair_exact_eval,
            )
            if candidates:
                pool = candidates[: min(len(candidates), max(3, self.xlarge_random_insert_gap_cand))]
                current = self._rng.choice(pool)['trial']
            else:
                current = self._append_task_to_shortest_with_station(current, tid)
        return self._clean_redundant_stations(current)

    # =========================================================================
    # Legacy repair 算子
    # =========================================================================

    def _repair_greedy(self, sol: List[List[int]], removed: List[int]) -> List[List[int]]:
        new = [list(route) for route in sol]
        order = self._filter_reachable_tids(removed)
        self._rng.shuffle(order)

        for tid in order:
            best_choice = None
            best_cost = float('inf')
            for k in range(self.K):
                route = new[k]
                for pos in range(len(route) + 1):
                    for seq in self._generate_insert_sequences(k, route, pos, tid):
                        trial = [list(r) for r in new]
                        for off, action in enumerate(seq):
                            trial[k].insert(pos + off, int(action))
                        trial = self._clean_redundant_stations(trial)
                        cost = self._evaluate(trial)
                        if cost < best_cost:
                            best_cost = cost
                            best_choice = (k, pos, seq)

            if best_choice is None:
                continue

            k, pos, seq = best_choice
            for off, action in enumerate(seq):
                new[k].insert(pos + off, int(action))
            new = self._clean_redundant_stations(new)

        return new

    def _repair_regret2(self, sol: List[List[int]], removed: List[int]) -> List[List[int]]:
        orig_k = self.regret_k
        try:
            self.regret_k = 2
            return self._repair_resource_regret(sol, removed)
        finally:
            self.regret_k = orig_k

    # =========================================================================
    # Local search / polishing
    # =========================================================================

    def _local_search_light(self, sol: List[List[int]], max_passes: int = 1) -> List[List[int]]:
        best = [list(route) for route in sol]
        best_cost = self._evaluate(best)

        for _ in range(max_passes):
            if self._work_time_low(0.75):
                break
            improved = False
            for _trial in range(max(1, self.light_ls_trials)):
                if self._work_time_low(0.75):
                    break
                task_locs = [
                    (k, pos)
                    for k, route in enumerate(best)
                    for pos, action in enumerate(route)
                    if 0 <= int(action) < self.N
                ]
                if not task_locs:
                    break

                move_kind = self._rng.random()
                trial = [list(route) for route in best]

                if move_kind < 0.45 or len(task_locs) < 2:
                    k1, p1 = self._rng.choice(task_locs)
                    k2 = self._rng.randrange(self.K)
                    p2 = self._rng.randint(0, len(trial[k2]))
                    if k1 == k2 and p2 in (p1, p1 + 1):
                        continue
                    task = trial[k1].pop(p1)
                    adj_p2 = p2 - 1 if k1 == k2 and p2 > p1 else p2
                    trial[k2].insert(adj_p2, task)
                elif move_kind < 0.75:
                    (k1, p1), (k2, p2) = self._rng.sample(task_locs, 2)
                    if k1 == k2 and p1 == p2:
                        continue
                    trial[k1][p1], trial[k2][p2] = trial[k2][p2], trial[k1][p1]
                else:
                    k1, p1 = self._rng.choice(task_locs)
                    seg_len = self._rng.choice((2, 3))
                    if p1 + seg_len > len(trial[k1]):
                        continue
                    segment = trial[k1][p1:p1 + seg_len]
                    if not all(0 <= int(action) < self.N for action in segment):
                        continue
                    k2 = self._rng.randrange(self.K)
                    p2 = self._rng.randint(0, len(trial[k2]))
                    if k1 == k2 and p2 >= p1 and p2 <= p1 + seg_len:
                        continue
                    del trial[k1][p1:p1 + seg_len]
                    adj_p2 = p2 - seg_len if k1 == k2 and p2 > p1 else p2
                    for off, action in enumerate(segment):
                        trial[k2].insert(adj_p2 + off, int(action))

                trial = self._clean_redundant_stations(trial)
                cost = self._evaluate(trial)
                if cost < best_cost - 1e-9:
                    best = trial
                    best_cost = cost
                    improved = True
                    break

            if not improved:
                break

        return best

    def _local_search(self, sol: List[List[int]], max_passes: int = 2) -> List[List[int]]:
        best = [list(route) for route in sol]
        best_cost = self._evaluate(best)

        for _ in range(max_passes):
            improved = False

            best_move = None
            best_delta = -1e-9

            # 1) relocate single task
            for k1 in range(self.K):
                for p1, action in enumerate(best[k1]):
                    if not (0 <= int(action) < self.N):
                        continue
                    for k2 in range(self.K):
                        for p2 in range(len(best[k2]) + 1):
                            if k1 == k2 and p2 in (p1, p1 + 1):
                                continue
                            trial = [list(route) for route in best]
                            task = trial[k1].pop(p1)
                            adj_p2 = p2 - 1 if k1 == k2 and p2 > p1 else p2
                            trial[k2].insert(adj_p2, task)
                            trial = self._clean_redundant_stations(trial)
                            cost = self._evaluate(trial)
                            delta = cost - best_cost
                            if delta < best_delta:
                                best_delta = delta
                                best_move = (trial, cost)
            if best_move is not None:
                best, best_cost = best_move
                improved = True
            if improved:
                continue

            # 2) Or-opt(1/2/3)
            best_move = None
            best_delta = -1e-9
            for seg_len in (1, 2, 3):
                for k1 in range(self.K):
                    route1 = best[k1]
                    if len(route1) < seg_len:
                        continue
                    for p1 in range(len(route1) - seg_len + 1):
                        segment = route1[p1:p1 + seg_len]
                        if not all(0 <= int(a) < self.N for a in segment):
                            continue
                        for k2 in range(self.K):
                            for p2 in range(len(best[k2]) + 1):
                                if k1 == k2 and p2 >= p1 and p2 <= p1 + seg_len:
                                    continue
                                trial = [list(route) for route in best]
                                del trial[k1][p1:p1 + seg_len]
                                adj_p2 = p2 - seg_len if k1 == k2 and p2 > p1 else p2
                                for off, action in enumerate(segment):
                                    trial[k2].insert(adj_p2 + off, int(action))
                                trial = self._clean_redundant_stations(trial)
                                cost = self._evaluate(trial)
                                delta = cost - best_cost
                                if delta < best_delta:
                                    best_delta = delta
                                    best_move = (trial, cost)
            if best_move is not None:
                best, best_cost = best_move
                improved = True

            if improved:
                continue

            # 3) cross-route 2-opt*
            best_move = None
            best_delta = -1e-9
            for k1 in range(self.K):
                for k2 in range(k1 + 1, self.K):
                    r1 = best[k1]
                    r2 = best[k2]
                    if len(r1) < 2 or len(r2) < 2:
                        continue
                    for i in range(1, len(r1)):
                        for j in range(1, len(r2)):
                            trial = [list(route) for route in best]
                            trial[k1] = r1[:i] + r2[j:]
                            trial[k2] = r2[:j] + r1[i:]
                            trial = self._clean_redundant_stations(trial)
                            cost = self._evaluate(trial)
                            delta = cost - best_cost
                            if delta < best_delta:
                                best_delta = delta
                                best_move = (trial, cost)
            if best_move is not None:
                best, best_cost = best_move
                improved = True
            if improved:
                continue

            # 4) swap single task
            best_move = None
            best_delta = -1e-9
            for k1 in range(self.K):
                for p1, action1 in enumerate(best[k1]):
                    if not (0 <= int(action1) < self.N):
                        continue
                    for k2 in range(k1, self.K):
                        start_p2 = p1 + 1 if k1 == k2 else 0
                        for p2 in range(start_p2, len(best[k2])):
                            action2 = best[k2][p2]
                            if not (0 <= int(action2) < self.N):
                                continue
                            trial = [list(route) for route in best]
                            trial[k1][p1], trial[k2][p2] = trial[k2][p2], trial[k1][p1]
                            trial = self._clean_redundant_stations(trial)
                            cost = self._evaluate(trial)
                            delta = cost - best_cost
                            if delta < best_delta:
                                best_delta = delta
                                best_move = (trial, cost)
            if best_move is not None:
                best, best_cost = best_move
                improved = True

            if improved:
                continue

            # 5) cross-exchange(1,1)/(2,1)
            best_move = None
            best_delta = -1e-9
            for k1 in range(self.K):
                for k2 in range(k1 + 1, self.K):
                    route1 = best[k1]
                    route2 = best[k2]
                    for len1, len2 in ((1, 1), (2, 1)):
                        if len(route1) < len1 or len(route2) < len2:
                            continue
                        for p1 in range(len(route1) - len1 + 1):
                            seg1 = route1[p1:p1 + len1]
                            if not all(0 <= int(a) < self.N for a in seg1):
                                continue
                            for p2 in range(len(route2) - len2 + 1):
                                seg2 = route2[p2:p2 + len2]
                                if not all(0 <= int(a) < self.N for a in seg2):
                                    continue
                                trial = [list(route) for route in best]
                                trial[k1] = route1[:p1] + list(seg2) + route1[p1 + len1:]
                                trial[k2] = route2[:p2] + list(seg1) + route2[p2 + len2:]
                                trial = self._clean_redundant_stations(trial)
                                cost = self._evaluate(trial)
                                delta = cost - best_cost
                                if delta < best_delta:
                                    best_delta = delta
                                    best_move = (trial, cost)
            if best_move is not None:
                best, best_cost = best_move
                improved = True

            if improved:
                continue

            # 6) intra-route reversal / 2-opt-like
            best_move = None
            best_delta = -1e-9
            for k in range(self.K):
                route = best[k]
                task_positions = [idx for idx, action in enumerate(route) if 0 <= int(action) < self.N]
                if len(task_positions) < 3:
                    continue
                for start_idx in range(len(task_positions) - 1):
                    for end_idx in range(start_idx + 1, len(task_positions)):
                        left = task_positions[start_idx]
                        right = task_positions[end_idx]
                        trial = [list(r) for r in best]
                        trial[k] = route[:left] + list(reversed(route[left:right + 1])) + route[right + 1:]
                        trial = self._clean_redundant_stations(trial)
                        cost = self._evaluate(trial)
                        delta = cost - best_cost
                        if delta < best_delta:
                            best_delta = delta
                            best_move = (trial, cost)
            if best_move is not None:
                best, best_cost = best_move
                improved = True

            if improved:
                continue

            # 7) station replace
            best_move = None
            best_delta = -1e-9
            for k in range(self.K):
                route = best[k]
                for pos, action in enumerate(route):
                    action = int(action)
                    if not (self.N <= action < self.N + self.M):
                        continue
                    for station_idx in range(self.M):
                        cand = self.N + station_idx
                        if cand == action:
                            continue
                        trial = [list(r) for r in best]
                        trial[k][pos] = cand
                        trial = self._clean_redundant_stations(trial)
                        cost = self._evaluate(trial)
                        delta = cost - best_cost
                        if delta < best_delta:
                            best_delta = delta
                            best_move = (trial, cost)
            if best_move is not None:
                best, best_cost = best_move
                improved = True

            if improved:
                continue

            # 8) station prune
            best_move = None
            best_delta = -1e-9
            for k in range(self.K):
                route = best[k]
                for pos, action in enumerate(route):
                    if not (self.N <= int(action) < self.N + self.M):
                        continue
                    trial = [list(r) for r in best]
                    del trial[k][pos]
                    trial = self._clean_redundant_stations(trial)
                    cost = self._evaluate(trial)
                    delta = cost - best_cost
                    if delta < best_delta:
                        best_delta = delta
                        best_move = (trial, cost)
            if best_move is not None:
                best, best_cost = best_move
                improved = True

            if not improved:
                break

        return best

    def _exact_polish(self, sol: List[List[int]], q_max: int = 10) -> List[List[int]]:
        if q_max <= 0:
            return sol

        _, breakdown = self._foj_feasible(sol, return_breakdown=True)
        target_k = self._longest_route_idx_from_breakdown(breakdown)
        tasks = [int(action) for action in sol[target_k] if 0 <= int(action) < self.N]
        if len(tasks) <= 2:
            return sol

        q = min(q_max, len(tasks))
        start = self._rng.randint(0, max(0, len(tasks) - q))
        fragment = tasks[start:start + q]
        partial, removed = self._remove_task_ids(sol, fragment)
        polished = self._repair_micro_milp_fragment(partial, removed)
        return self._clean_redundant_stations(polished)

    # =========================================================================
    # 工具
    # =========================================================================

    def _temperature_at(self, it: int) -> float:
        progress = (it + 1) / max(self.max_iter, 1)
        if progress <= 0.40:
            phase_prog = progress / 0.40
            return max(1e-3, self.sa_T0 * (0.92 + 0.08 * (1.0 - phase_prog)))
        if progress <= 0.80:
            phase_prog = (progress - 0.40) / 0.40
            return max(1e-3, self.sa_T0 * 0.90 * (self.sa_alpha ** (phase_prog * self.max_iter * 0.50)))
        phase_prog = (progress - 0.80) / 0.20
        return max(1e-3, self.sa_T0 * 0.18 * (0.35 ** phase_prog))

    def _contextual_weights(self, weights: np.ndarray, op_names: List[str], breakdown: Dict, stagnation: int) -> np.ndarray:
        boosted = np.array(weights, dtype=np.float64)
        infeas = (
            float(breakdown.get('foj_unreachable_penalty', 0.0))
            + float(breakdown.get('foj_energy_penalty', 0.0))
            + float(breakdown.get('foj_revisit_penalty', 0.0))
            + float(breakdown.get('foj_horizon_penalty', 0.0))
        )
        tail_proxy = float(breakdown.get('tail_proxy', 0.0))
        balance_proxy = float(breakdown.get('route_time_std_proxy', 0.0))
        tw_pressure = float(breakdown.get('foj_tw_penalty', 0.0))
        if stagnation < self.update_period * 2:
            for idx, name in enumerate(op_names):
                if name in {'controlled_split', 'large_pulse'}:
                    boosted[idx] *= 0.30
                elif name == 'random_route':
                    boosted[idx] *= 0.60
        if infeas <= 1e-9 and tw_pressure <= 1e-9:
            for idx, name in enumerate(op_names):
                if name in {'energy_charge_block', 'slack_critical_block', 'station_aware_greedy'}:
                    boosted[idx] *= 0.35
        if infeas > 1e-9:
            for idx, name in enumerate(op_names):
                if name in {'energy_charge_block', 'slack_critical_block', 'station_energy_block'}:
                    boosted[idx] *= 1.8
                if name in {'resource_regret_k', 'station_aware_greedy', 'regret_balanced'}:
                    boosted[idx] *= 1.6
        if tail_proxy > 1e-9:
            for idx, name in enumerate(op_names):
                if name in {
                    'pareto_workload',
                    'tail_path_aware',
                    'tail_route_block',
                    'station_path_saving',
                    'station_energy_block',
                    'workload_balance_removal',
                    'tail_critical_removal',
                    'station_detour_removal',
                    'makespan_balance',
                    'controlled_split',
                }:
                    boosted[idx] *= 1.5
        if balance_proxy > 1e-9:
            for idx, name in enumerate(op_names):
                if name in {'pareto_workload', 'workload_balance_removal', 'line_temporal_shaw', 'controlled_split'}:
                    boosted[idx] *= 1.4
        if stagnation >= self.update_period * 2:
            for idx, name in enumerate(op_names):
                if name in {'makespan_balance', 'controlled_split'}:
                    boosted[idx] *= 2.0
        if stagnation >= self.update_period * 3:
            for idx, name in enumerate(op_names):
                if name in {'large_pulse', 'random_route'}:
                    boosted[idx] *= 2.0
                if name in {'corridor_block', 'micro_milp_fragment'}:
                    boosted[idx] *= 1.5
        return boosted

    def _select_destroy_operator(self, breakdown: Dict, stagnation: int) -> int:
        names = [name for name, _ in self.destroy_ops]
        weights = self._contextual_weights(self.d_weights, names, breakdown, stagnation)
        if len(self.d_total_count) and int(np.min(self.d_total_count)) < self.operator_warmup_trials:
            weights = np.ones_like(weights)
        return self._select(weights)

    def _select_repair_operator(self, breakdown: Dict, stagnation: int) -> int:
        names = [name for name, _ in self.repair_ops]
        weights = self._contextual_weights(self.r_weights, names, breakdown, stagnation)
        if len(self.r_total_count) and int(np.min(self.r_total_count)) < self.operator_warmup_trials:
            weights = np.ones_like(weights)
        return self._select(weights)

    def _find_destroy_idx_by_name(self, name: str) -> Optional[int]:
        for idx, (op_name, _) in enumerate(self.destroy_ops):
            if op_name == name:
                return idx
        return None

    def _strategic_restart(self, best_sol: List[List[int]], best_cost: float):
        sol, cost, breakdown = self._hard_restart()
        if cost > best_cost + 1e-9:
            return deepcopy(best_sol), best_cost, self._evaluate(best_sol, strict=True, return_breakdown=True)[1]
        return sol, cost, breakdown

    def _adaptive_destroy_size(self, it: int, last_improve_it: int) -> int:
        stagnation = max(0, it - last_improve_it)
        base = self.destroy_min
        extra = min(0.45, 0.025 * (stagnation // max(self.update_period, 1)))
        frac = min(self.destroy_max, base + extra)
        q = max(1, int(frac * self.N))
        if self.xlarge_fast_mode and self.xlarge_destroy_q_max > 0:
            q = min(q, max(1, self.xlarge_destroy_q_max))
        if self.N <= 30 and self.global_destroy_prob > 0.0 and self._rng.random() < self.global_destroy_prob:
            q = self.N
        return q

    def _select(self, weights: np.ndarray) -> int:
        total = float(weights.sum())
        if total <= 0:
            return self._rng.randint(0, len(weights) - 1)
        probs = weights / total
        r = self._rng.random()
        cum = 0.0
        for idx, p in enumerate(probs):
            cum += float(p)
            if r <= cum:
                return idx
        return len(weights) - 1

    def _update_weights(self, stagnation: int = 0):
        for idx in range(len(self.d_weights)):
            history = self.d_score_history[idx]
            if len(history) >= 3:
                mean_score = float(np.mean(history))
                count = float(self.d_total_count[idx])
                confidence = count / (count + 5.0)
                self.d_weights[idx] = max(mean_score * confidence, self.weight_min)
            else:
                self.d_weights[idx] = max(self.d_weights[idx], 1.0)
        for idx in range(len(self.r_weights)):
            history = self.r_score_history[idx]
            if len(history) >= 3:
                mean_score = float(np.mean(history))
                count = float(self.r_total_count[idx])
                confidence = count / (count + 5.0)
                self.r_weights[idx] = max(mean_score * confidence, self.weight_min)
            else:
                self.r_weights[idx] = max(self.r_weights[idx], 1.0)
