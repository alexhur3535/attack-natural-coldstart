"""v2 solver checks. Run with bin/py -m pytest -q tests/test_v2.py"""
import numpy as np

from src.models import linear as L
from src.v2 import kplae as K


def _data(seed=0, m=120, n=30, p=0.15):
    rng = np.random.default_rng(seed)
    X = (rng.random((m, n)) < p).astype(np.float64)
    X[:, -2:] = 0                      # two zero-frequency columns
    P = rng.random((n, n))
    np.fill_diagonal(P, 0)
    P /= P.sum(1, keepdims=True)
    return X, P


def _direct(G, lam, mu, P, nu, Q, ridge):
    """Brute-force per-column KKT solve."""
    n = len(G)
    B = np.zeros((n, n))
    for j in range(n):
        A = (1 + nu[j]) * G + np.diag(lam + ridge) + mu[j] * np.eye(n)
        r = G[:, j] + mu[j] * P[:, j] + nu[j] * G @ Q[:, j]
        Ai = np.linalg.inv(A)
        b = Ai @ r
        b -= Ai[:, j] * (b[j] / Ai[j, j])
        B[:, j] = b
    np.fill_diagonal(B, 0)
    return B


def test_ease_and_krease():
    X, P = _data()
    G = X.T @ X
    assert np.abs(K.solve(G, 50.0) - L.fit_ease(X, 50.0)).max() < 1e-10
    assert np.abs(K.solve(G, 50.0, mu=20.0, P=P) - L.fit_krease(X, 50.0, 20.0, P)).max() < 1e-10


def test_general_columns_match_bruteforce():
    X, P = _data(1)
    G = X.T @ X
    n = len(G)
    rng = np.random.default_rng(3)
    mu, nu = rng.random(n) * 30, np.zeros(n)
    ridge = rng.random(n) * 5
    B = K.solve(G, 10.0, mu=mu, P=P, ridge=ridge)
    assert np.abs(B - _direct(G, 10.0, mu, P, nu, P, ridge)).max() < 1e-9
    nu = rng.random(n) * 3
    B = K.solve(G, 10.0, mu=mu, P=P, nu=nu, Q=P.T)
    assert np.abs(B - _direct(G, 10.0, mu, P, nu, P.T, np.zeros(n))).max() < 1e-9


def test_l3ae_formula():
    """L3AE code (ext/L3AE_CIKM2025 encoder/models/linear_cf/l3ae.py, commit 1fda7fb) equals solve()."""
    X, _ = _data(2)
    F = np.random.default_rng(4).standard_normal((16, X.shape[1]))     # dims x items
    C = K.ease_on_gram(F.T @ F, 1.0)
    rX, rE = 5.0, 7.0
    P2 = np.linalg.inv(X.T @ X + (rX + rE) * np.eye(X.shape[1]))
    P2C = P2 @ C
    Bref = rE * P2C - P2 * ((1 + rE * np.diag(P2C)) / np.diag(P2))[None, :]
    np.fill_diagonal(Bref, 0)
    assert np.abs(K.solve(X.T @ X, rX, mu=rE, P=C) - Bref).max() < 1e-9


def test_dan_matches_reference_code():
    """DAN EASE_DAN (ext/DAN code/model.py, commit fc28a95) with our c+1 change switched off."""
    X, _ = _data(5)
    X[:, -2:] = (np.random.default_rng(6).random((len(X), 2)) < 0.2)   # no zero columns here
    a_cfg, beta, lam, p = 0.3, 0.5, 20.0, 0.25
    c, nu = X.sum(0), X.sum(1)
    G = (X * np.power(nu, -beta)[:, None]).T @ X
    lm = lam + p / (1 - p) * c
    Pm = np.linalg.inv(G + np.diag(lm))
    Bd = np.eye(len(G)) - Pm / np.diag(Pm)
    ipt = np.power(c, -a_cfg)
    Wref = Bd * (1 / ipt)[:, None] * ipt[None, :]
    np.fill_diagonal(Wref, 0)
    B = K.solve(K.gram(X, beta), lam, ridge=p / (1 - p) * c)
    W = B * np.power(c, a_cfg)[:, None] * np.power(c, -a_cfg)[None, :]
    assert np.abs(W - Wref).max() < 1e-8


def test_cold_columns_get_prior_mass():
    X, P = _data(7)
    B0 = K.solve(X.T @ X, 50.0)
    B1 = K.solve(X.T @ X, 50.0, mu=20.0, P=P)
    assert np.abs(B0[:, -2:]).max() < 1e-12
    assert np.abs(B1[:, -2:]).max() > 1e-4


def test_rp3beta_k_reduces_to_rp3beta():
    from src.v2 import baselines as BL
    X, P = _data(8)
    for a in (0.75, 1.0, 1.25):
        assert np.abs(BL.rp3beta_k(X, P, a, 0.5, 0.0) - BL.rp3beta(X, a, 0.5)).max() < 1e-12
    W = BL.rp3beta_k(X, P, 1.0, 0.5, 0.3)
    assert np.abs(W[:, -2:]).max() > 0          # cold targets reachable through the knowledge step


def test_missing_not_zero_columns():
    X, P = _data(9)
    miss = X.sum(0) == 0
    B = K.solve(X.T @ X, 50.0, mu=20.0, P=P, missing=miss)
    ref = 20.0 / 70.0 * P[:, miss]
    ref[np.flatnonzero(miss), np.arange(miss.sum())] = 0
    assert np.abs(B[:, miss] - ref).max() < 1e-12
    assert np.abs(B[:, ~miss] - K.solve(X.T @ X, 50.0, mu=20.0, P=P)[:, ~miss]).max() < 1e-12


def test_cold_column_is_filtered_prior():
    """Proposition (v2 S2). For an item j with an all-zero training column and p_jj = 0, the KP-LAE column is
    b_j = mu_j (G + (lam + mu_j) I)^-1 p_j. eta = 0 and the reconstruction term plays no role, so the column is
    the prior passed through a ridge filter that shrinks it along directions of heavy co-occurrence."""
    X, P = _data(10)
    G = X.T @ X
    lam, mu = 50.0, 20.0
    B = K.solve(G, lam, mu=mu, P=P)
    n = len(G)
    F = np.linalg.inv(G + (lam + mu) * np.eye(n))
    for j in np.flatnonzero(X.sum(0) == 0):
        ref = mu * F @ P[:, j]
        assert abs(ref[j]) < 1e-12
        assert np.abs(B[:, j] - ref).max() < 1e-12


def test_p5_strict_validation_has_no_new_techniques():
    from src.eval import common as C
    from src.v2 import protocols_v2 as P2
    ds = C.data()
    s = P2.p5(ds.X, ds.techs, 0)
    cold = s.meta["cold"]
    assert s.Xtr[:, cold].sum() == 0
    assert s.val.obs[:, cold].sum() == 0 and s.val.hid[:, cold].sum() == 0
    assert s.test.hid[:, cold].sum() > 0


def test_p6_matches_new_technique_frequencies():
    from src.eval import common as C
    from src.eval import protocols as PR
    from src.v2 import protocols_v2 as P2
    ds = C.data()
    for seed in (0, 1):
        s = P2.p6(ds.X, ds.techs, seed)
        cold, new = s.meta["cold"], P2.new_mask(ds.techs)
        assert cold.sum() == new.sum() and not (cold & new).any()
        tr, va, _ = PR._three_way(PR._report_perm(len(ds.X), seed), PR.RATIOS)
        f = ds.X[np.concatenate([tr, va])].sum(0)
        assert (f[cold] > 0).all()
        assert abs(np.median(f[cold]) - np.median(f[new])) <= 2


def test_zero_columns_tie_exactly_after_scoring():
    """Items never observed in the fit matrix have exact weight rows of 0 under EASE-type models without a prior. On
    the real data K.solve returns them as +-1e-17 eigendecomposition noise (P4 dev seed 2, 8e-18). A report that
    observes only such items then has a noise row, which the row z-score blows up. dev.score must turn it into an
    exact tie, whatever the noise, so the stable sort orders by index."""
    from src.v2 import dev as D
    X, _ = _data(3)
    G = X.T @ X
    obs = X[:40].copy()
    obs[:5] = 0
    obs[:5, -2:] = 1                   # reports that observe only the two zero-frequency items
    rng = np.random.default_rng(0)
    for ridge in (None, 0.3 / 0.7 * X.sum(0)):
        B = K.solve(G, 50.0, ridge=ridge)
        outs = []
        for _ in range(2):             # two noise draws stand for two BLAS thread counts
            Bn = B.copy()
            Bn[-2:, :] += rng.normal(0, 1e-17, (2, B.shape[1]))
            S = D.score(Bn, obs, X.sum(0), 0.0)
            assert np.all(S[:5] == S[:5, :1])
            assert np.all(S == np.round(S, D.TIE_DECIMALS))
            outs.append(np.argsort(-S, axis=1, kind="stable"))
        assert np.array_equal(outs[0], outs[1])


def test_ties_are_not_broken_in_column_order():
    """Columns are in ATT&CK ID order, which follows age and frequency. Tied items must not be ranked in that order.
    A model with all cold scores tied, whose targets are the lowest-index cold items, gets about the random
    cold-only R@10 (10/100) instead of 1."""
    from src.eval import protocols as PR
    from src.v2 import dev as D
    n, m = 200, 50
    tm = np.zeros(n, dtype=bool)
    tm[:100] = True
    hid = np.zeros((m, n))
    hid[:, :10] = 1
    obs = np.zeros((m, n))
    obs[:, 150] = 1
    fold = PR.Fold(obs, hid, np.arange(m), tm)
    S = np.zeros((m, n))
    S[:, 100:] = 1.0
    out = D.ev(S, fold, np.ones(n))
    assert abs(out["coldonly_R@10"] - 0.1) < 1e-12     # expected ties. 10 slots over 100 tied cold items
    # strict orders are unaffected
    S2 = np.tile(-np.arange(n, dtype=float), (m, 1))
    assert D.ev(S2, fold, np.ones(n))["coldonly_R@10"] == 1.0


def test_expected_ties_match_stable_without_ties_and_brute_force_with_ties():
    from src.eval import metrics as M
    from src.eval import protocols as PR
    rng = np.random.default_rng(1)
    m, n = 30, 40
    hid = (rng.random((m, n)) < 0.15).astype(float)
    hid[:, 0] = 1
    obs = np.zeros((m, n))
    fold = PR.Fold(obs, hid, np.arange(m))
    freq = rng.integers(0, 50, n).astype(float)
    S = rng.random((m, n))                                   # no ties
    a, b = M.evaluate(S, fold, freq), M.evaluate(S, fold, freq, ties="expected")
    for k in ("R@10", "R@20", "NDCG@20", "tailR@20<20"):
        assert abs(a[k] - b[k]) < 1e-12, k
    St = np.round(rng.random((m, n)) * 4) / 4                # heavy ties
    e = M.evaluate(St, fold, freq, ties="expected")
    acc = {k: 0.0 for k in ("R@10", "R@20", "NDCG@20")}
    R = 4000
    for _ in range(R):                                       # random order inside ties via a random column order
        pi = rng.permutation(n)
        r = M.evaluate(St[:, pi], PR.Fold(obs[:, pi], hid[:, pi], np.arange(m)), freq[pi])
        for k in acc:
            acc[k] += r[k] / R
    for k in acc:
        assert abs(acc[k] - e[k]) < 0.01, (k, acc[k], e[k])
