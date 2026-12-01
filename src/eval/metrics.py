"""Ranking metrics. Per-report arrays are returned so that paired bootstrap can be run.

evaluate(S, fold, freq) where
  S     (m, n) scores for the fold's reports
  fold  Fold with obs, hid, optional target_mask
  freq  (n,) training frequency of each technique (from the matrix the model was fit on)

Ranking. Observed items get -inf unless exclude_obs=False. Ties are broken by
technique index (stable sort), except ties='pessimistic' which reproduces TIE's
rank(method='max') <= k rule, and ties='expected' (v2, 2026-11-29) which gives the expectation over a uniformly
random order inside each tie group. An item with g strictly higher items and t items at its score (itself included)
is in the top k with probability clip((k - g) / t, 0, 1), and its expected NDCG discount is the mean discount of
positions g+1 .. g+t (0 beyond k). Exact by linearity, deterministic, independent of the column order.
"""
from __future__ import annotations

import numpy as np

KS = (10, 20, 50)
TAIL_THRESHOLDS = (20, 5)


def _topk(S: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-S, axis=1, kind="stable")[:, :k]


def _hits_pessimistic(S: np.ndarray, k: int) -> np.ndarray:
    """1 where rank(method='max', descending) <= k, i.e. #items with score >= s_j is <= k."""
    srt = np.sort(S, axis=1)  # ascending
    n = S.shape[1]
    out = np.zeros_like(S)
    for i in range(len(S)):
        ge = n - np.searchsorted(srt[i], S[i], side="left")
        out[i] = ge <= k
    return out


def _rank_counts(S):
    """g = #items with a strictly higher score, t = #items with the same score (itself included), per entry."""
    srt = np.sort(S, axis=1)
    n = S.shape[1]
    g = np.empty(S.shape, dtype=np.int64)
    t = np.empty(S.shape, dtype=np.int64)
    for i in range(len(S)):
        hi = np.searchsorted(srt[i], S[i], side="right")
        lo = np.searchsorted(srt[i], S[i], side="left")
        g[i] = n - hi
        t[i] = hi - lo
    return g, t


def _hits_expected(S, k, gt=None):
    g, t = _rank_counts(S) if gt is None else gt
    return np.clip((k - g) / t, 0.0, 1.0)


def _disc_expected(S, k, gt=None):
    """Expected NDCG discount of every entry under a random order inside ties (0 for positions beyond k)."""
    g, t = _rank_counts(S) if gt is None else gt
    n = S.shape[1]
    d = np.zeros(n + 1)
    kk = min(k, n)
    d[1:kk + 1] = 1.0 / np.log2(np.arange(2, kk + 2))
    cum = np.cumsum(d)                       # cum[p] = sum of discounts of positions 1..p
    return (cum[np.minimum(g + t, n)] - cum[g]) / t


def topk_matrix(S, k, ties="stable", gt=None):
    if ties == "pessimistic":
        return _hits_pessimistic(S, k)
    if ties == "expected":
        return _hits_expected(S, k, gt)
    M = np.zeros_like(S)
    np.put_along_axis(M, _topk(S, k), 1.0, axis=1)
    return M


def evaluate(S, fold, freq, exclude_obs=True, ties="stable", per_report=False):
    S = np.array(S, dtype=np.float64, copy=True)
    obs, hid = fold.obs, fold.hid
    if exclude_obs:
        S[obs > 0] = -np.inf
    tm = getattr(fold, "target_mask", None)
    if tm is not None:
        hid = hid * tm[None, :]
    valid = hid.sum(1) > 0
    S, obs, hid = S[valid], obs[valid], hid[valid]
    nh = hid.sum(1)
    out, pr = {"n_reports": int(valid.sum())}, {}
    gt = _rank_counts(S) if ties == "expected" else None
    tops = {k: topk_matrix(S, k, ties, gt) for k in KS}
    for k in KS:
        r = (tops[k] * hid).sum(1) / nh
        pr[f"R@{k}"] = r
    # NDCG@20 (binary gains, idcg over min(|hid|, k))
    k = 20
    order = _topk(S, k)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    if ties == "expected":
        dcg = (_disc_expected(S, k, gt) * hid).sum(1)
    else:
        g = np.take_along_axis(hid, order, axis=1)
        dcg = (g * disc[: g.shape[1]]).sum(1)
    idcg = np.array([disc[: min(int(h), len(disc))].sum() for h in nh])
    pr["NDCG@20"] = dcg / idcg
    # tail recall@20 (hits among hidden items with train freq < thr, over reports with >=1 such item)
    hit20 = tops[20] * hid
    for thr in TAIL_THRESHOLDS:
        tail = freq < thr
        th, tk = hid[:, tail], hit20[:, tail]
        m = th.sum(1) > 0
        v = np.full(len(hid), np.nan)
        v[m] = tk[m].sum(1) / th[m].sum(1)
        pr[f"tailR@20<{thr}"] = v
        out[f"n_tail<{thr}"] = int(m.sum())
    for key, v in pr.items():
        out[key] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    # catalogue coverage@20 and mean recommended popularity (over the stable top-20)
    top20 = order
    out["Cov@20"] = float(len(np.unique(top20)) / S.shape[1])
    out["AvgPop@20"] = float(freq[top20].mean())
    if per_report:
        out["per_report"] = pr
        out["rows"] = fold.rows[valid]
    return out
