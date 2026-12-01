"""Evaluation protocols P0-P4 (handoff section 6).

Every protocol returns a `Split` with
  Xtr      training matrix used for model selection (train only)
  Xfit     training matrix used for the final test-time fit (train + val, except P0/P4)
  val/test `Fold`s: obs (input rows), hid (targets), rows (report indices)
Observed items are always excluded from ranking by the evaluator, except in the
TIE-faithful P0 variant.

Seeds. Report permutation uses random.Random(seed) (same as the probe), the
observed/hidden fold of test reports uses np.random.default_rng(seed) and of val
reports default_rng(seed + 100).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

EARLY_TACTICS = ("reconnaissance", "resource-development", "initial-access", "execution")


@dataclass
class Fold:
    obs: np.ndarray
    hid: np.ndarray
    rows: np.ndarray
    target_mask: np.ndarray = None   # optional (n,) bool, items counted as targets (P4)


@dataclass
class Split:
    name: str
    seed: int
    Xtr: np.ndarray
    Xfit: np.ndarray
    val: Fold
    test: Fold
    meta: dict = field(default_factory=dict)


def half_fold(Xs: np.ndarray, rows: np.ndarray, seed: int) -> Fold:
    """Per report with >=2 items: shuffle, hidden = first floor(k/2), observed = rest.
    Identical to `fold` in the probe scripts."""
    rng = np.random.default_rng(seed)
    obs = np.zeros_like(Xs)
    hid = np.zeros_like(Xs)
    keep = []
    for i, row in enumerate(Xs):
        pos = np.flatnonzero(row)
        if len(pos) < 2:
            continue
        rng.shuffle(pos)
        h = len(pos) // 2
        obs[i, pos[h:]] = 1
        hid[i, pos[:h]] = 1
        keep.append(i)
    keep = np.array(keep, dtype=int)
    return Fold(obs[keep], hid[keep], rows[keep])


# Report split train/val/test. 72/8/20 (decided 2026-11-18, see audit_log note).
# 80/10/10 left about 67 test reports with rare targets per seed (dev seed 0).
RATIOS = (0.72, 0.08, 0.20)


def _report_perm(n_reports: int, seed: int) -> list:
    idx = list(range(n_reports))
    random.Random(seed).shuffle(idx)
    return idx


def _three_way(idx: list, ratios=RATIOS):
    a = int(ratios[0] * len(idx))
    b = int((ratios[0] + ratios[1]) * len(idx))
    return np.array(idx[:a]), np.array(idx[a:b]), np.array(idx[b:])


def _assemble(name, X, tr, va, te, seed, meta=None) -> Split:
    val = half_fold(X[va], va, seed + 100)
    test = half_fold(X[te], te, seed)
    fit = np.concatenate([tr, va])
    return Split(name, seed, X[tr], X[fit], val, test,
                 dict(meta or {}, train_rows=tr, val_rows=va, test_rows=te))


# P1. report-level 72/8/20 (RATIOS)
def p1(X: np.ndarray, seed: int, ratios=RATIOS) -> Split:
    tr, va, te = _three_way(_report_perm(len(X), seed), ratios)
    return _assemble("P1", X, tr, va, te, seed)


# P2. source-disjoint. reports sharing any normalised reference URL form one group
def p2(X: np.ndarray, comp: np.ndarray, seed: int, ratios=RATIOS) -> Split:
    rng = random.Random(seed)
    groups = {}
    for u, c in enumerate(comp):
        groups.setdefault(int(c), []).append(u)
    keys = sorted(groups)
    rng.shuffle(keys)
    tr, va, te, cnt, N = [], [], [], 0, len(X)
    for c in keys:
        tgt = tr if cnt < ratios[0] * N else (va if cnt < (ratios[0] + ratios[1]) * N else te)
        tgt.extend(groups[c])
        cnt += len(groups[c])
    return _assemble("P2", X, np.array(tr), np.array(va), np.array(te), seed,
                     dict(n_groups=len(keys), max_group=max(len(g) for g in groups.values())))


# P3. tactic order. observe techniques whose earliest tactic is early, predict the rest
def tactic_fold(Xs: np.ndarray, rows: np.ndarray, early: np.ndarray) -> Fold:
    obs = Xs * early[None, :]
    hid = Xs * (~early)[None, :]
    keep = np.flatnonzero((obs.sum(1) > 0) & (hid.sum(1) > 0))
    return Fold(obs[keep], hid[keep], rows[keep])


def p3(X: np.ndarray, early: np.ndarray, seed: int, ratios=RATIOS) -> Split:
    tr, va, te = _three_way(_report_perm(len(X), seed), ratios)
    fit = np.concatenate([tr, va])
    return Split("P3", seed, X[tr], X[fit], tactic_fold(X[va], va, early),
                 tactic_fold(X[te], te, early), dict(train_rows=tr, val_rows=va, test_rows=te))


def p3r(X: np.ndarray, early: np.ndarray, seed: int, ratios=RATIOS) -> Split:
    """E16 (11/21, post hoc, pre-registered). Random-mask control for P3. Same reports and the same number of
    observed techniques per report as P3, but the observed ones are drawn at random from all of the report's
    techniques (rng seed + 700 for test, seed + 800 for validation). The rest is hidden."""
    s3 = p3(X, early, seed, ratios)

    def rnd(f3: Fold, rng_seed: int) -> Fold:
        rng = np.random.default_rng(rng_seed)
        obs, hid = np.zeros_like(f3.obs), np.zeros_like(f3.hid)
        for i in range(len(f3.rows)):
            pos = np.flatnonzero((f3.obs[i] + f3.hid[i]) > 0)
            k = int((f3.obs[i] > 0).sum())
            pick = rng.choice(pos, size=k, replace=False)
            obs[i, pick] = 1
            hid[i, np.setdiff1d(pos, pick)] = 1
        return Fold(obs, hid, f3.rows)
    return Split("P3R", seed, s3.Xtr, s3.Xfit, rnd(s3.val, seed + 800), rnd(s3.test, seed + 700), s3.meta)


def early_mask(techs: list, tactics_of: dict, order: list) -> np.ndarray:
    """True if the technique's earliest tactic (by matrix order) is one of EARLY_TACTICS."""
    pos = {t: i for i, t in enumerate(order)}
    out = np.zeros(len(techs), dtype=bool)
    for j, t in enumerate(techs):
        tacs = [x for x in tactics_of.get(t, []) if x in pos]
        if tacs:
            out[j] = min(tacs, key=pos.get) in EARLY_TACTICS
    return out


# P4. cold-start techniques. 10% of techniques (frequency-stratified) removed from training
def cold_set(freq: np.ndarray, frac: float, seed: int, n_strata: int = 10) -> np.ndarray:
    """Sort techniques with freq>0 by frequency, cut into n_strata equal-size strata,
    sample round(frac * |stratum|) from each."""
    rng = np.random.default_rng(seed + 400)
    cand = np.flatnonzero(freq > 0)
    order = cand[np.argsort(-freq[cand], kind="stable")]
    chosen = []
    for s in np.array_split(order, n_strata):
        k = int(round(frac * len(s)))
        if k:
            chosen.extend(rng.choice(s, size=k, replace=False).tolist())
    mask = np.zeros(len(freq), dtype=bool)
    mask[chosen] = True
    return mask


def p4(X: np.ndarray, seed: int, frac: float = 0.1, ratios=RATIOS) -> Split:
    """Same report split and folds as P1. Cold columns are zeroed in the training
    matrix. Final fit uses train only (val reports would re-introduce the cold items).
    Only hidden cold items are targets."""
    tr, va, te = _three_way(_report_perm(len(X), seed), ratios)
    cold = cold_set(X[np.concatenate([tr, va])].sum(0), frac, seed)
    Xtr = X[tr].copy()
    Xtr[:, cold] = 0
    val = half_fold(X[va], va, seed + 100)
    test = half_fold(X[te], te, seed)
    val.target_mask = cold
    test.target_mask = cold
    return Split("P4", seed, Xtr, Xtr, val, test,
                 dict(cold=cold, train_rows=tr, val_rows=va, test_rows=te))


# P0. TIE interaction-level split
def p0(X: np.ndarray, seed: int, test_ratio: float = 0.2, val_ratio: float = 0.1) -> Split:
    """Port of tie.matrix_builder.ReportTechniqueMatrixBuilder.build_train_test_validation
    (MITRE CTID Technique Inference Engine, commit 9dae153, Apache License 2.0).
    One random interaction per report is forced into training, then val_ratio and
    test_ratio of ALL interactions are sampled (in that order) from the rest.
    Ratios follow TIE's cli.py (test 0.2, validation 0.1).
    Rows of val/test folds are all reports (TIE averages with skipna, so reports
    without targets are dropped by the evaluator)."""
    rng = random.Random(seed)
    idx = [tuple(x) for x in np.argwhere(X > 0)]
    n_obs = len(idx)
    assert X.shape[0] <= n_obs * (1 - test_ratio - val_ratio)
    by_row = {}
    for r, c in idx:
        by_row.setdefault(r, []).append((r, c))
    keep = {rng.sample(v, k=1)[0] for v in by_row.values()}
    rest = sorted(set(idx) - keep)
    val_set = set(rng.sample(rest, k=math.floor(val_ratio * n_obs)))
    rest = sorted(set(rest) - val_set)
    test_set = set(rng.sample(rest, k=math.floor(test_ratio * n_obs)))
    train_set = set(idx) - val_set - test_set

    def mat(s):
        M = np.zeros_like(X)
        for r, c in s:
            M[r, c] = 1
        return M

    Mtr, Mva, Mte = mat(train_set), mat(val_set), mat(test_set)
    rows = np.arange(len(X))
    keep_va = Mva.sum(1) > 0
    keep_te = Mte.sum(1) > 0
    val = Fold(Mtr[keep_va], Mva[keep_va], rows[keep_va])
    # TIE fits on training interactions only (cli.py / engine.fit_with_validation) and
    # scores test reports from their training interactions. Mirror that.
    test = Fold(Mtr[keep_te], Mte[keep_te], rows[keep_te])
    return Split("P0", seed, Mtr, Mtr, val, test, dict(n_obs=n_obs))
