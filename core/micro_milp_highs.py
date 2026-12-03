"""Open-source HiGHS backend for the Micro-MILP fragment reconstruction operator (R5).

Extends `ALNSSolver` with a `scipy.optimize.milp` (HiGHS) implementation of Eq. (22)
so that the full JUTACS-ALNS framework runs without requiring a commercial solver license.
"""
from __future__ import annotations

import time
from typing import Dict, List

import numpy as np

from core.jutacs_alns import ALNSSolver

try:
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    _HAVE_SCIPY_MILP = True
except Exception:  # pragma: no cover
    _HAVE_SCIPY_MILP = False


class JUTACSALNSSolver(ALNSSolver):
    """JUTACS-ALNS solver using open-source HiGHS for Micro-MILP fragment repair (R5)."""

    def __init__(self, env, alns_cfg=None, seed: int = 42):
        cfg = dict(alns_cfg or {})
        self.micro_milp_backend = str(cfg.pop("MICRO_MILP_BACKEND", "highs_fast")).lower()
        super().__init__(env, cfg, seed=seed)
        self.r5_stats = dict(
            calls=0,
            too_large=0,
            no_model=0,
            milp_solved=0,
            milp_optimal=0,
            milp_timeout_with_sol=0,
            milp_nosol=0,
            milp_kept=0,
            beam_kept=0,
            errors=0,
            milp_time_s=0.0,
            total_time_s=0.0,
            max_vars=0,
        )

    def _build_highs_fragment_data(self, routes: List[List[int]], removed: List[int]):
        removed = [int(t) for t in removed if 0 <= int(t) < self.N]
        if not removed or len(removed) > self.exact_max_q:
            return None
        gap_contexts = self._gap_contexts(routes)
        candidate_gap_ids = set()
        for tid in removed:
            scored = []
            for gap in gap_contexts:
                score = self._approx_gap_score(gap, tid)
                if np.isfinite(score):
                    scored.append((score, gap["gap_id"]))
            if not scored:
                return None
            scored.sort(key=lambda it: it[0])
            top = scored[: max(1, self.micro_milp_gap_cand)]
            candidate_gap_ids.update(g for _, g in top)
        gap_by_id = {g["gap_id"]: g for g in gap_contexts if g["gap_id"] in candidate_gap_ids}
        if not gap_by_id:
            return None

        dur, tw_e, tw_l, prio = {}, {}, {}, {}
        for tid in removed:
            key = ("task_entry", tid, "task_exit", tid)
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

        start_time, start_arc, end_arc, trans_arc = {}, {}, {}, {}
        for gap_id, gap in gap_by_id.items():
            start_time[gap_id] = float(gap["start_time"])
            for tid in removed:
                ft_start, _ = self._travel(gap["start_node"], ("task_entry", tid))
                if not np.isfinite(ft_start):
                    continue
                start_arc[(gap_id, tid)] = float(ft_start)
                nxt = gap["next_action"]
                if nxt is None:
                    end_arc[(tid, gap_id)] = 0.0
                else:
                    ft_end, _ = self._travel(("task_exit", tid), self._action_as_next_node(nxt))
                    if np.isfinite(ft_end):
                        end_arc[(tid, gap_id)] = float(ft_end)
            for i in removed:
                for j in removed:
                    if i == j:
                        continue
                    ft_ij, _ = self._travel(("task_exit", i), ("task_entry", j))
                    if np.isfinite(ft_ij):
                        trans_arc[(i, j)] = float(ft_ij)
        if not start_arc:
            return None
        return dict(
            gaps=gap_by_id,
            removed=removed,
            dur=dur,
            tw_e=tw_e,
            tw_l=tw_l,
            prio=prio,
            start_time=start_time,
            start_arc=start_arc,
            end_arc=end_arc,
            trans_arc=trans_arc,
        )

    def _solve_fragment_highs(self, md: Dict, time_limit: float):
        """Solve Eq. (22) Micro-MILP fragment subproblem using SciPy HiGHS."""
        gaps, removed = md["gaps"], md["removed"]
        dur, tw_e, tw_l, prio = md["dur"], md["tw_e"], md["tw_l"], md["prio"]
        start_time, start_arc, end_arc, trans_arc = (
            md["start_time"],
            md["start_arc"],
            md["end_arc"],
            md["trans_arc"],
        )
        idx: Dict[tuple, int] = {}
        lb: List[float] = []
        ub: List[float] = []
        integ: List[int] = []
        c: List[float] = []

        def add_var(key, lo, hi, is_int, cost=0.0):
            idx[key] = len(lb)
            lb.append(lo)
            ub.append(hi)
            integ.append(1 if is_int else 0)
            c.append(cost)

        nrem = float(len(removed))
        max_late = float(self.cfg.get("MAX_LATE_RATIO", 5.0))
        max_early = float(self.cfg.get("MAX_EARLY_RATIO", 2.0))
        w_early = float(self.cfg.get("W_EARLY_RATIO", 0.3))
        pen_late = abs(float(self.cfg.get("TASK_PENALTY_LATE", -5.0)))
        p_fly = float(self.cfg.get("P_FLY", 1.0))

        ykeys = [(g, t) for g in gaps for t in removed if (g, t) in start_arc]
        for k in ykeys:
            add_var(("y",) + k, 0, 1, True)
        for k in start_arc:
            add_var(("s",) + k, 0, 1, True, p_fly * start_arc[k])
        for k in end_arc:
            add_var(("e",) + k, 0, 1, True, p_fly * end_arc[k])
        yset = set(ykeys)
        xkeys = [
            (g, i, j)
            for g in gaps
            for i in removed
            for j in removed
            if i != j and (i, j) in trans_arc and (g, i) in yset and (g, j) in yset
        ]
        for k in xkeys:
            add_var(("x",) + k, 0, 1, True, p_fly * trans_arc[(k[1], k[2])])
        for t in removed:
            add_var(("arr", t), 0.0, np.inf, False)
        for g in gaps:
            add_var(("gf", g), 0.0, np.inf, False)
        add_var(("z",), 0.0, np.inf, False, float(self.micro_tail_lambda))
        for k in ykeys:
            add_var(("u",) + k, 0.0, nrem, False)
        for t in removed:
            add_var(("late", t), 0.0, max_late, False, pen_late * prio[t])
            add_var(("early", t), 0.0, max_early, False, pen_late * prio[t] * w_early)

        rows: List[int] = []
        cols: List[int] = []
        vals: List[float] = []
        rlo: List[float] = []
        rhi: List[float] = []

        def add_con(terms, lo, hi):
            r = len(rlo)
            for key, v in terms:
                rows.append(r)
                cols.append(idx[key])
                vals.append(float(v))
            rlo.append(lo)
            rhi.append(hi)

        for t in removed:
            add_con([(("y", g, t), 1.0) for g in gaps if (g, t) in yset], 1.0, 1.0)
        for g in gaps:
            st = [("s", g, t) for t in removed if (g, t) in start_arc]
            en = [("e", t, g) for t in removed if (t, g) in end_arc]
            if st:
                add_con([(k, 1.0) for k in st], -np.inf, 1.0)
            if en:
                add_con([(k, 1.0) for k in en], -np.inf, 1.0)
            if st and en:
                add_con([(k, 1.0) for k in st] + [(k, -1.0) for k in en], 0.0, 0.0)

        xset = set(xkeys)
        for g in gaps:
            for t in removed:
                if (g, t) not in yset:
                    continue
                inc, out = [], []
                if (g, t) in start_arc:
                    inc.append(("s", g, t))
                for p in removed:
                    if p != t and (g, p, t) in xset:
                        inc.append(("x", g, p, t))
                if (t, g) in end_arc:
                    out.append(("e", t, g))
                for n in removed:
                    if n != t and (g, t, n) in xset:
                        out.append(("x", g, t, n))
                add_con([(k, 1.0) for k in inc] + [(("y", g, t), -1.0)], 0.0, 0.0)
                add_con([(k, 1.0) for k in out] + [(("y", g, t), -1.0)], 0.0, 0.0)

        M = max(1.0, float(self.cfg.get("MAX_EPISODE_TIME", 5000.0)) * 2.0)
        for g in gaps:
            add_con([(("gf", g), 1.0)], start_time[g], np.inf)
            for t in removed:
                if (g, t) not in start_arc:
                    continue
                add_con([(("arr", t), 1.0), (("s", g, t), -M)], start_time[g] + start_arc[(g, t)] - M, np.inf)
                add_con([(("u", g, t), 1.0), (("s", g, t), -1.0)], 0.0, np.inf)
            for (gg, i, j) in xkeys:
                if gg != g:
                    continue
                add_con(
                    [(("arr", j), 1.0), (("arr", i), -1.0), (("x", g, i, j), -M)],
                    dur[i] + trans_arc[(i, j)] - M,
                    np.inf,
                )
                add_con([(("u", g, j), 1.0), (("u", g, i), -1.0), (("x", g, i, j), -M)], 1.0 - M, np.inf)
            for t in removed:
                if (t, g) not in end_arc:
                    continue
                add_con([(("gf", g), 1.0), (("arr", t), -1.0), (("e", t, g), -M)], dur[t] + end_arc[(t, g)] - M, np.inf)
            add_con([(("z",), 1.0), (("gf", g), -1.0)], 0.0, np.inf)

        for t in removed:
            span = max(tw_l[t] - tw_e[t], 1e-6)
            add_con([(("late", t), 1.0), (("arr", t), -1.0 / span)], -tw_l[t] / span, np.inf)
            add_con([(("early", t), 1.0), (("arr", t), 1.0 / span)], tw_e[t] / span, np.inf)

        nv = len(lb)
        self.r5_stats["max_vars"] = max(self.r5_stats["max_vars"], nv)
        A = coo_matrix((vals, (rows, cols)), shape=(len(rlo), nv)).tocsr()
        res = milp(
            c=np.asarray(c),
            integrality=np.asarray(integ),
            bounds=Bounds(np.asarray(lb), np.asarray(ub)),
            constraints=LinearConstraint(A, np.asarray(rlo), np.asarray(rhi)),
            options=dict(time_limit=max(0.05, float(time_limit)), mip_rel_gap=0.0, disp=False),
        )
        self._last_milp_obj = float(res.fun) if res.x is not None else None
        if res.x is None:
            return res.status, None, None
        xv = res.x
        s_val = {k: xv[idx[("s",) + k]] for k in start_arc}
        x_val = {k: xv[idx[("x",) + k]] for k in xkeys}
        return res.status, s_val, x_val

    def _repair_micro_milp_fragment(self, sol, removed):
        t0 = time.perf_counter()
        self.r5_stats["calls"] += 1
        try:
            return self._highs_fragment_repair(sol, removed)
        finally:
            self.r5_stats["total_time_s"] += time.perf_counter() - t0

    def _highs_fragment_repair(self, sol, removed):
        removed = list(dict.fromkeys(int(t) for t in removed if 0 <= int(t) < self.N))
        if not removed:
            return [list(r) for r in sol]
        if self.micro_milp_backend == "beam" or not _HAVE_SCIPY_MILP or self.micro_milp_time_limit <= 0.0:
            return self._repair_exact_fragment(sol, removed)
        if len(removed) > self.exact_max_q or self.exact_max_q <= 0:
            self.r5_stats["too_large"] += 1
            return self._repair_resource_regret(sol, removed)
        md = self._build_highs_fragment_data(sol, removed)
        if md is None:
            self.r5_stats["no_model"] += 1
            return self._repair_exact_fragment(sol, removed)
        try:
            tm = time.perf_counter()
            status, s_val, x_val = self._solve_fragment_highs(md, self.micro_milp_time_limit)
            self.r5_stats["milp_time_s"] += time.perf_counter() - tm
            if s_val is None:
                self.r5_stats["milp_nosol"] += 1
                return self._repair_exact_fragment(sol, removed)
            self.r5_stats["milp_solved"] += 1
            self.r5_stats["milp_optimal" if status == 0 else "milp_timeout_with_sol"] += 1
            gaps, rem = md["gaps"], md["removed"]
            orders: Dict[int, List[int]] = {}
            for g in gaps:
                first = next((t for t in rem if (g, t) in s_val and s_val[(g, t)] > 0.5), None)
                if first is None:
                    continue
                order = [int(first)]
                cur = first
                seen = {first}
                while True:
                    nxt = next((c for c in rem if c != cur and (g, cur, c) in x_val and x_val[(g, cur, c)] > 0.5), None)
                    if nxt is None or nxt in seen:
                        break
                    order.append(int(nxt))
                    seen.add(nxt)
                    cur = nxt
                orders[g] = order

            rebuilt = [list(r) for r in sol]
            grouped = sorted(orders.items(), key=lambda it: (gaps[it[0]]["uav"], gaps[it[0]]["pos"]))
            off = {k: 0 for k in range(self.K)}
            for g, order in grouped:
                gap = dict(gaps[g])
                u = int(gap["uav"])
                gap["pos"] = int(gap["pos"]) + off[u]
                before = len(rebuilt[u])
                rebuilt = self._insert_task_at_gap(rebuilt, gap, order)
                off[u] += len(rebuilt[u]) - before
            rebuilt = self._clean_redundant_stations(rebuilt)
            rebuilt = self._local_search(rebuilt, max_passes=max(1, self.local_search_passes // 2))
            if self.micro_milp_backend == "highs_fast":
                self.r5_stats["milp_kept"] += 1
                return rebuilt
            fallback = self._repair_exact_fragment(sol, removed)
            if self._evaluate(rebuilt) < self._evaluate(fallback) - 1e-9:
                self.r5_stats["milp_kept"] += 1
                return rebuilt
            self.r5_stats["beam_kept"] += 1
            return fallback
        except Exception:
            self.r5_stats["errors"] += 1
            return self._repair_exact_fragment(sol, removed)

    def solve(self, verbose: bool = True):
        out = super().solve(verbose=verbose)
        out["micro_milp_backend"] = self.micro_milp_backend
        out["r5_stats"] = dict(self.r5_stats)
        return out
