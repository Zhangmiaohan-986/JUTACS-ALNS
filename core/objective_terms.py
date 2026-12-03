"""Shared objective terms used by training reward and baseline evaluation."""

from __future__ import annotations


def compute_tw_penalty(
    arrival: float,
    tw_e: float,
    tw_l: float,
    priority: float,
    cfg: dict,
) -> float:
    """Soft time-window penalty aligned with benchmark FOJ."""
    pen_late = abs(float(cfg.get('TASK_PENALTY_LATE', -5.0)))
    w_early_ratio = float(cfg.get('W_EARLY_RATIO', 0.3))
    max_early = float(cfg.get('MAX_EARLY_RATIO', 2.0))
    max_late = float(cfg.get('MAX_LATE_RATIO', 5.0))
    span = max(float(tw_l) - float(tw_e), 1e-6)
    pri = float(priority)

    if arrival < tw_e:
        early_ratio = min((float(tw_e) - float(arrival)) / span, max_early)
        return pen_late * w_early_ratio * early_ratio * pri
    if arrival <= tw_l:
        return 0.0

    late_ratio = min((float(arrival) - float(tw_l)) / span, max_late)
    return pen_late * late_ratio * pri
