"""Seed-stratified paired bootstrap over test reports, and Holm correction.

Per-report metric arrays come from results/runs/<P>/seed<s>/<model>__<crit>.npz.
Point estimate = mean over seeds of the per-seed mean. A bootstrap replicate resamples
reports with replacement inside every seed (same indices for both models of a pair)
and recomputes that statistic. NaN entries (e.g. reports without tail targets) are
dropped per replicate with nanmean.
"""
from __future__ import annotations

import numpy as np

B_DEFAULT = 1000


def _seed_mean(arrs, idxs):
    return np.mean([np.nanmean(a[i]) for a, i in zip(arrs, idxs)])


def bootstrap_ci(per_seed, B=B_DEFAULT, seed=12345, alpha=0.05):
    """per_seed. list of 1-d arrays (one per seed)."""
    rng = np.random.default_rng(seed)
    est = np.mean([np.nanmean(a) for a in per_seed])
    reps = np.empty(B)
    for b in range(B):
        idxs = [rng.integers(0, len(a), len(a)) for a in per_seed]
        reps[b] = _seed_mean(per_seed, idxs)
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return est, lo, hi


def paired_bootstrap(per_seed_a, per_seed_b, B=B_DEFAULT, seed=12345, alpha=0.05):
    """Difference a - b. Arrays of a seed must be aligned on the same reports.
    Returns (diff, lo, hi, p_two_sided)."""
    rng = np.random.default_rng(seed)
    for a, b in zip(per_seed_a, per_seed_b):
        assert len(a) == len(b)
    d_seed = [a - b for a, b in zip(per_seed_a, per_seed_b)]
    est = np.mean([np.nanmean(d) for d in d_seed])
    reps = np.empty(B)
    for r in range(B):
        idxs = [rng.integers(0, len(d), len(d)) for d in d_seed]
        reps[r] = _seed_mean(d_seed, idxs)
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    # two-sided bootstrap p (share of replicates on the other side of 0, doubled)
    p = 2 * min(np.mean(reps <= 0), np.mean(reps >= 0))
    return est, lo, hi, min(1.0, p)


def holm(pvals):
    """Holm step-down adjusted p-values, same order as input."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj
