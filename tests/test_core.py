"""Unit tests for protocols, metrics and KR-EASE. Run. python -I -m pytest -q tests"""
import numpy as np
import pytest

from src.data import dataset
from src.eval import protocols as P
from src.eval import metrics as M
from src.models import linear as L
from src.knowledge import stix


@pytest.fixture(scope="module")
def ds():
    return dataset.load()


@pytest.fixture(scope="module")
def att():
    return stix.load()


def test_dataset_counts(ds):
    assert ds.X.shape == (6269, 627)
    assert int(ds.X.sum()) == 48204
    assert np.median(ds.X.sum(1)) == 5


def test_p1_disjoint_and_ratio(ds):
    s = P.p1(ds.X, seed=5)
    tr, va, te = s.meta["train_rows"], s.meta["val_rows"], s.meta["test_rows"]
    assert len(set(tr) & set(va)) == len(set(tr) & set(te)) == len(set(va) & set(te)) == 0
    assert len(tr) + len(va) + len(te) == len(ds.X)
    assert abs(len(te) / len(ds.X) - P.RATIOS[2]) < 0.002
    # folds partition each kept test row, obs and hid disjoint, both nonempty
    f = s.test
    assert np.all(f.obs * f.hid == 0)
    assert np.allclose(f.obs + f.hid, ds.X[f.rows])
    assert (f.obs.sum(1) >= 1).all() and (f.hid.sum(1) >= 1).all()
    assert np.all(f.hid.sum(1) == ds.X[f.rows].sum(1) // 2)
    # Xfit = train + val reports, never test
    assert s.Xfit.shape[0] == len(tr) + len(va)


def test_p1_seed_changes_split(ds):
    a, b = P.p1(ds.X, 5), P.p1(ds.X, 6)
    assert set(a.meta["test_rows"]) != set(b.meta["test_rows"])
    c = P.p1(ds.X, 5)
    assert np.array_equal(a.meta["test_rows"], c.meta["test_rows"]) and np.array_equal(a.test.hid, c.test.hid)


def test_p2_no_url_shared_across_parts(ds):
    s = P.p2(ds.X, ds.comp, seed=5)
    parts = [s.meta["train_rows"], s.meta["val_rows"], s.meta["test_rows"]]
    url_sets = [set().union(*[ds.urls[u] for u in p]) for p in parts]
    assert not (url_sets[0] & url_sets[2]) and not (url_sets[0] & url_sets[1]) and not (url_sets[1] & url_sets[2])
    comps = [set(ds.comp[p]) for p in parts]
    assert not (comps[0] & comps[2])


def test_p3_tactic_fold(ds, att):
    early = P.early_mask(ds.techs, {t: att.tactics(t) for t in ds.techs}, att.tactic_order)
    assert 0 < early.sum() < len(early)
    s = P.p3(ds.X, early, seed=5)
    f = s.test
    assert np.all(f.obs[:, ~early] == 0) and np.all(f.hid[:, early] == 0)
    assert np.allclose(f.obs + f.hid, ds.X[f.rows])


def test_p4_cold(ds):
    s = P.p4(ds.X, seed=5)
    cold = s.meta["cold"]
    fit_freq = ds.X[np.concatenate([s.meta["train_rows"], s.meta["val_rows"]])].sum(0)
    assert abs(cold.sum() - 0.1 * (fit_freq > 0).sum()) <= 6
    assert s.Xtr[:, cold].sum() == 0
    r = M.evaluate(np.random.default_rng(0).normal(size=s.test.obs.shape), s.test, s.Xtr.sum(0))
    assert r["n_reports"] > 0


def test_p0_tie_split(ds):
    s = P.p0(ds.X, seed=5)
    n_obs = int(ds.X.sum())
    n_tr, n_te = int(s.Xtr.sum()), int(s.test.hid.sum())
    n_va = int(s.val.hid.sum())
    assert n_tr + n_va + n_te == n_obs
    assert n_te == int(0.2 * n_obs) and n_va == int(0.1 * n_obs)
    assert (s.Xtr.sum(1) >= 1).all()   # every report keeps a training interaction
    assert np.all(s.test.obs * s.test.hid == 0)


def _tiny_fold():
    obs = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], float)
    hid = np.array([[0, 1, 1, 0, 0], [0, 0, 0, 0, 1]], float)
    return P.Fold(obs, hid, np.arange(2))


def test_metrics_by_hand():
    f = _tiny_fold()
    S = np.array([[9, 8, 1, 7, 0], [9, 9, 1, 2, 3]], float)
    freq = np.array([100, 30, 3, 50, 10], float)
    import src.eval.metrics as mm
    old = mm.KS
    mm.KS = (1, 2, 20)
    try:
        r = mm.evaluate(S, f, freq)
    finally:
        mm.KS = old
    # report 0 after excluding item 0: ranking 1,3,2,4 -> R@1 = 1/2, R@2 = 1/2
    # report 1 after excluding item 1: ranking 0,4,3,2 -> R@1 = 0, R@2 = 1
    assert r["R@1"] == pytest.approx(0.25) and r["R@2"] == pytest.approx(0.75)
    # tail <20: report0 item2 (freq 3) hit at top-20, report1 item4 (freq 10) hit
    assert r["tailR@20<20"] == pytest.approx(1.0)
    # tail <5: only report0 item2
    assert r["n_tail<5"] == 1
    # NDCG@20 report0 hits at ranks 1 and 3 -> (1 + 1/log2(4)) / (1 + 1/log2(3))
    nd0 = (1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3))
    nd1 = (1 / np.log2(3)) / 1.0
    assert r["NDCG@20"] == pytest.approx((nd0 + nd1) / 2)


def test_pessimistic_ties():
    S = np.array([[1.0, 1.0, 1.0, 0.0]])
    h = M._hits_pessimistic(S, 2)
    assert h.sum() == 0   # three tied at top -> rank(max)=3 > 2
    h = M._hits_pessimistic(S, 3)
    assert h[0, :3].sum() == 3


def test_krease_mu0_equals_ease(ds):
    X = ds.X[:2000]
    Be = L.fit_ease(X, 200.0)
    rng = np.random.default_rng(0)
    Pm = rng.random((ds.n, ds.n)); np.fill_diagonal(Pm, 0)
    Bk = L.fit_krease(X, 200.0, 0.0, Pm)
    assert np.abs(Bk - Be).max() < 1e-10
    assert np.abs(np.diag(Bk)).max() == 0


def test_krease_diag_zero_and_stationarity(ds):
    X = ds.X[:1500]
    n = ds.n
    rng = np.random.default_rng(1)
    Pm = rng.random((n, n)) * (rng.random((n, n)) < 0.05); np.fill_diagonal(Pm, 0)
    lam, mu = 100.0, 50.0
    B = L.fit_krease(X, lam, mu, Pm)
    G = X.T @ X
    # gradient of the objective (halved) must be diagonal (absorbed by multipliers)
    grad = (G + (lam + mu) * np.eye(n)) @ B - G - mu * Pm
    off = grad - np.diag(np.diag(grad))
    assert np.abs(off).max() < 1e-8
    assert np.abs(np.diag(B)).max() == 0


def test_krease_cold_column_from_prior(ds):
    X = ds.X[:1500].copy()
    j = 5
    X[:, j] = 0
    n = ds.n
    rng = np.random.default_rng(2)
    Pm = rng.random((n, n)); np.fill_diagonal(Pm, 0)
    assert np.abs(L.fit_ease(X, 200.0)[:, j]).max() < 1e-12
    Bk = L.fit_krease(X, 200.0, 100.0, Pm)
    assert np.abs(Bk[:, j]).max() > 1e-6
    # column j equals mu * Q P[:, j] restricted off-diagonal (no data term)
    G = X.T @ X
    Q = np.linalg.inv(G + 300.0 * np.eye(n))
    col = 100.0 * Q @ Pm[:, j]
    col = col - Q[:, j] * (col[j] / Q[j, j])
    assert np.allclose(Bk[:, j], col, atol=1e-10)


def test_probe_reproduction_ease_seed0(ds):
    """EASE on the probe's 80/20 seed-0 split reproduces the probe pipeline."""
    import random
    idx = list(range(len(ds.X))); random.Random(0).shuffle(idx); c = int(.8 * len(idx))
    tr, te = np.array(idx[:c]), np.array(idx[c:])
    f = P.half_fold(ds.X[te], te, 0)
    B = L.fit_ease(ds.X[tr], 200.0)
    r = M.evaluate(f.obs @ B, f, ds.X[tr].sum(0))
    assert 0.49 < r["R@20"] < 0.53


def test_holm_and_bootstrap():
    from src.eval import stats as ST
    adj = ST.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    rng = np.random.default_rng(0)
    a = [rng.random(300) for _ in range(3)]
    b = [x - 0.1 for x in a]
    d, lo, hi, p = ST.paired_bootstrap(a, b, B=200)
    assert abs(d - 0.1) < 1e-12 and lo <= d <= hi and p < 0.01
    est, lo, hi = ST.bootstrap_ci(a, B=200)
    assert lo < est < hi


def test_prior_specs():
    from src.eval import common as C
    from src.knowledge import matrices as KM
    ds, att = C.data(), C.attack()
    s = C.split("P1", 0)
    pr = C.priors(s, ["th", "use", "useleak", "all", "all-txt"])
    ref = KM.prior({"txt": KM.k_txt(ds.techs, att), "hier": KM.k_hier(ds.techs)}, {"txt": 1, "hier": 1})
    assert np.array_equal(pr["th"], ref)
    for P_ in pr.values():
        assert np.allclose(np.diag(P_), 0)
        rs = P_.sum(1)
        assert np.all(rs <= 1 + 1e-9) and np.all(rs >= -1e-12)   # sources missing for a row shrink its sum (as in krease_check.py)
    mats, rels = C.base_mats()
    K0, d0 = KM.k_use(ds.techs, att, rels=rels)
    assert d0 == 0 and np.array_equal(K0, mats["use_leak"])
    K1, d1 = KM.k_use(ds.techs, att, exclude_urls=C.eval_urls(s), rels=rels)
    assert d1 > 0 and not np.array_equal(K1, K0)


def test_krease_equals_ease_lam_plus_mu_plus_prior_term(ds):
    """B_KR(lam, mu) = B_EASE(lam + mu) + mu (C - Q diag(diag(C) / diag(Q))), C = Q P (off-diagonal)."""
    X = ds.X[:1500]
    n = ds.n
    lam, mu = 100.0, 50.0
    rng = np.random.default_rng(1)
    Pm = rng.random((n, n)); np.fill_diagonal(Pm, 0)
    Bk = L.fit_krease(X, lam, mu, Pm)
    Be = L.fit_ease(X, lam + mu)
    Q = np.linalg.inv(X.T @ X + (lam + mu) * np.eye(n))
    C = Q @ Pm
    corr = mu * (C - Q * (np.diag(C) / np.diag(Q))[None, :])
    off = ~np.eye(n, dtype=bool)
    assert np.abs((Bk - Be - corr)[off]).max() < 1e-8
