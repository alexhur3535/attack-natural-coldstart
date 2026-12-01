"""v2 development runs on dev seeds 0-2 only (validation selection, then the dev seed's test fold).

usage. bin/py src/v2/dev.py --protocol P1 --seeds 0 1 2 --models ease krease_th l3ae_bge ...
writes results/v2/dev/<P>/seed<s>/<model>.json and prints a one-line summary per model.

Every closed-form model is scored as z(x B) - gamma log(f + 1) like v1. Selection rules
  overall  max validation R@20
  tail     max validation rare R@20 (f < 20) with R@20 within 0.01 of the best
  cold     (P4, P5) max validation cold R@20 with all-target R@20 within 0.01 of the best
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import protocols as PR  # noqa: E402
from src.knowledge import matrices as KM  # noqa: E402
from src.models import linear as L  # noqa: E402
from src.v2 import baselines as BL  # noqa: E402
from src.v2 import kplae as K  # noqa: E402
from src.v2 import protocols_v2 as P2  # noqa: E402
from src.models import neural as N  # noqa: E402
SEED, DEVICE = [0], ['/CPU:0']

OUT = C.ROOT / "results" / "v2" / "dev"
DEV = (0, 1, 2)
MODE = {"name": "dev", "seeds": DEV, "out": OUT}     # run_test_v2.py switches this to the frozen test mode
CACHE = C.ROOT / "results" / "v2" / "cache"
SCORE_ONLY = ("gamma", "w")                          # hyperparameters that change scoring, not the fitted state
RELS = ("txt", "hier", "tac", "dc", "mit", "emb")


def grid(**axes):
    return [dict(zip(axes, v)) for v in itertools.product(*axes.values())]


# ------------------------------------------------------------------ knowledge
@lru_cache(maxsize=1)
def rel_mats():
    """Split-independent relation priors (row top-50, row-normalised) and raw features."""
    mats, _ = C.base_mats()
    mats = {**mats, "emb": KM.k_emb(C.data().techs, C.EMB_PATH)}
    return {r: KM.topk_rownorm(mats[r], 50) for r in RELS}


@lru_cache(maxsize=1)
def tfidf():
    ds, att = C.data(), C.attack()
    V = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2).fit_transform(
        [att.text(t) for t in ds.techs])
    return V.toarray()


@lru_cache(maxsize=1)
def bge():
    z = np.load(C.EMB_PATH)
    assert list(z["tids"]) == list(C.data().techs)
    E = z["E"].astype(np.float64)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def nnls_weights(X, lam=200.0, rels=RELS):
    """KD1. Non-negative least squares fit of the EASE weights of the fit matrix onto the relation priors,
    off-diagonal warm-warm entries only. Returns (weights dict, R^2)."""
    B = L.fit_ease(X, lam)
    warm = X.sum(0) > 0
    m = np.outer(warm, warm)
    np.fill_diagonal(m, False)
    A = np.stack([rel_mats()[r][m] for r in rels], 1)
    y = B[m]
    w, res = nnls(A, y)
    r2 = 1 - res ** 2 / ((y - y.mean()) ** 2).sum()
    return dict(zip(rels, w)), float(r2)


def mix(weights):
    tot = sum(weights.values())
    if tot <= 0:
        return np.zeros_like(rel_mats()["txt"])
    return sum((v / tot) * rel_mats()[r] for r, v in weights.items() if v > 0)


# ------------------------------------------------------------------ models
LAM4 = [100.0, 200.0, 500.0, 1000.0]


def spec(name):
    """name -> (grid, fit(X, hp) -> B or popularity vector, uses_gamma)."""
    th = {"txt": 1, "hier": 1}
    if name == "pop":
        return [{}], lambda X, hp: X.sum(0).astype(float)
    if name == "iknn":
        return [{}], lambda X, hp: L.fit_iknn(X)
    if name == "rp3b":
        return grid(alpha=[0.5, 0.75, 1.0, 1.25], beta=[0.0, 0.25, 0.5, 0.75, 1.0]), \
            lambda X, hp: BL.rp3beta(X, hp["alpha"], hp["beta"])
    if name in ("rp3b_kth", "rp3b_kall"):
        w = th if name == "rp3b_kth" else {r: 1 for r in RELS}
        return grid(alpha=[0.75, 1.0, 1.25], beta=[0.25, 0.5, 0.75], rho=[0.0, 0.03, 0.1, 0.3, 0.6]), \
            lambda X, hp, _w=w: BL.rp3beta_k(X, mix(_w), hp["alpha"], hp["beta"], hp["rho"])
    if name == "multvae":     # v1 grid and code (src/models/neural.py), CPU when the GPUs are busy
        from src.models import registry
        return registry.build()["multvae"].grid, lambda X, hp: mv_fit(X, hp)
    if name == "hier_rule":
        return [{}], lambda X, hp: KM.k_hier(C.data().techs)
    if name == "content_th":
        return [{}], lambda X, hp: mix(th)
    if name == "content_nnls":
        return [{}], lambda X, hp: mix(nnls_weights(X)[0])
    if name == "ease":
        return grid(lam=[50.0, 100.0, 200.0, 500.0, 1000.0]), lambda X, hp: L.fit_ease(X, hp["lam"])
    if name == "ease_pop":
        return grid(lam=LAM4, gamma=[0.0, 0.05, 0.1, 0.2, 0.3]), lambda X, hp: L.fit_ease(X, hp["lam"])
    if name == "edlae":
        return grid(lam=[50.0, 100.0, 200.0, 500.0, 1000.0], p=[0.1, 0.25, 0.5, 0.75]), \
            lambda X, hp: K.solve(X.T @ X, hp["lam"], ridge=hp["p"] / (1 - hp["p"]) * X.sum(0))
    if name == "ease_dan":
        return grid(lam=LAM4, a=[0.0, 0.15, 0.3, 0.5], beta=[0.0, 0.5, 1.0], p=[0.0, 0.3]), \
            lambda X, hp: K.dan_rescale(K.solve(K.gram(X, hp["beta"]), hp["lam"],
                                                ridge=hp["p"] / (1 - hp["p"]) * X.sum(0)), X.sum(0), hp["a"])
    if name == "krease_th":     # v1 grid
        return grid(lam=[50.0, 100.0, 200.0, 500.0, 1000.0], mu=[0.0, 10.0, 50.0, 100.0, 500.0],
                    gamma=[0.0, 0.05, 0.1, 0.2]), \
            lambda X, hp: K.solve(X.T @ X, hp["lam"], mu=hp["mu"], P=mix(th))
    if name in ("l3ae_bge", "l3ae_tfidf"):
        feats = bge if name == "l3ae_bge" else tfidf
        return grid(lam=LAM4, mu=[10.0, 50.0, 100.0, 500.0, 1000.0], regF=[0.1, 1.0, 10.0]), \
            lambda X, hp: K.solve(X.T @ X, hp["lam"], mu=hp["mu"],
                                  P=_l3ae_prior(feats.__name__, hp["regF"]))
    if name == "marec":
        return grid(lam=LAM4, alpha=[0.003, 0.01, 0.03, 0.1], slope=[10.0, 100.0, 1000.0], pct=[10.0, 30.0]), \
            lambda X, hp: K.solve(X.T @ X, hp["lam"],
                                  nu=K.marec_weight(X.sum(0), hp["slope"], hp["pct"]) ** 2,
                                  Q=hp["alpha"] * K.smoothed_cosine(tfidf(), 0.0))
    if name in ("krease_th_m", "l3ae_tfidf_m"):   # missing-not-zero versions of the v1 and L3AE priors
        base_name = name[:-2]
        g0, f0 = spec(base_name)
        def fit_m(X, hp, _b=base_name):
            P = mix(th) if _b == "krease_th" else _l3ae_prior("tfidf", hp["regF"])
            return K.solve(X.T @ X, hp["lam"], mu=hp["mu"], P=P, missing=X.sum(0) == 0)
        return g0, fit_m
    if name in ("kplae_nnls", "kplae_uni", "kplae_nnls_m", "kplae_uni_m"):
        def fit(X, hp, _n=name):
            w = nnls_weights(X)[0] if _n.startswith("kplae_nnls") else {r: 1 for r in RELS}
            miss = (X.sum(0) == 0) if _n.endswith("_m") else None
            return K.solve(X.T @ X, hp["lam"], mu=hp["mu"] * K.gate(X.sum(0), hp["g"]), P=mix(w), missing=miss)
        return grid(lam=LAM4, mu=[50.0, 100.0, 500.0, 1000.0], g=[0.0, 1.0, 2.0], gamma=[0.0, 0.1]), fit
    raise KeyError(name)


def mv_fit(X, hp):
    """Mult-VAE fit with a disk cache keyed by the fit matrix, the hyperparameters and the seed (the same fit is
    reused by multvae and route)."""
    import hashlib
    key = hashlib.sha1(np.ascontiguousarray(X, dtype=np.float32).tobytes()).hexdigest()[:16]
    tag = f"{key}_s{SEED[0]}_l{hp['latent']}_b{hp['beta']}_e{hp['epochs']}"
    f = CACHE / "multvae" / f"{tag}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files if k != "latent"}, int(z["latent"])
    W, latent = N.fit_multvae(X, latent=hp["latent"], beta=hp["beta"], epochs=hp["epochs"], seed=SEED[0],
                              device=DEVICE[0])
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, latent=latent, **W)
    return W, latent


def _selected(proto, seed, model, crit="overall"):
    return json.loads((MODE["out"] / proto / f"seed{seed}" / f"{model}.json").read_text())["selected"][crit]


W_ROUTE = [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]


def route_spec(name, proto, seed):
    """'route' (v2 practical recipe, designed on dev seeds 2026-11-28). Collaborative evidence where it exists,
    knowledge where it does not. S = (1 - w) zw(Mult-VAE) + w z(RP3beta-K), zw = row z-score over items seen in the
    fit matrix, and an item never seen there gets the row minimum of the Mult-VAE term (no collaborative evidence),
    so its rank comes only from the knowledge step of RP3beta-K. Both bases keep their own overall selection of the
    same seed (P1 for P4 and P5, the protocol itself otherwise). Only w is searched (7 values)."""
    sp = "P1" if proto in ("P4", "P5", "P6") else proto
    hm, hr = _selected(sp, seed, "multvae"), _selected(sp, seed, "rp3b_kall")
    _, fr = spec("rp3b_kall")

    def fit(X, hp):
        return {"route": True, "mv": mv_fit(X, hm), "W": fr(X, hr), "warm": X.sum(0) > 0}
    return [{"mv": hm, "rk": hr, "w": w} for w in W_ROUTE], fit


def multvae_spec(proto, seed):
    """Mult-VAE on P4 and P5 reuses the P1 selections of the same seed (same report split), 18 configs on CPU are
    too slow to repeat per protocol. The grid is the distinct P1 overall and tail choices."""
    g = []
    for c in ("overall", "tail"):
        h = _selected("P1", seed, "multvae", c)
        if h not in g:
            g.append(h)
    return g, spec("multvae")[1]


@lru_cache(maxsize=8)
def _l3ae_prior(feat, regF):
    F = bge() if feat == "bge" else tfidf()
    return K.ease_on_gram(F @ F.T, regF)


TIE_DECIMALS = 10
SNAP_REL = 1e-10


def _snap(S):
    S = np.asarray(S, dtype=np.float64)
    tol = SNAP_REL * (np.abs(S).max() if S.size else 0.0)
    return np.where(np.abs(S) <= tol, 0.0, S)


def score(B, obs, freq, gamma, w=None):
    """Row-z-scored scores, rounded to TIE_DECIMALS (v2, 2026-11-29, before the freeze).
    Why. K.solve works through an eigendecomposition, so a score that is exactly 0 in exact arithmetic comes out as
    +-1e-17 noise whose sign depends on the BLAS thread count. The case that mattered is a report whose observed
    items were all unseen in the fit matrix. Its whole row is 0 in exact arithmetic, and the row z-score (eps 1e-9)
    blew the noise up to 1e-9 and ordered the items by it. On P4 dev this changed validation R@20 by up to 0.008
    between 1 and 8 threads and flipped selections of edlae and ease_dan.
    Fix. Raw linear scores within SNAP_REL of the largest absolute score are set to 0 before the z-score (exact zeros
    stay exact, an all-zero row becomes an exact tie), and the final scores are rounded, so ties stay ties and the
    stable sort breaks them by item index."""
    return np.round(_score_raw(B, obs, freq, gamma, w), TIE_DECIMALS)


def _score_raw(B, obs, freq, gamma, w=None):
    if isinstance(B, dict) and B.get("route"):
        m = N.score_multvae(B["mv"], obs)
        warm = B["warm"]
        mw = m[:, warm]
        zm = np.empty_like(m)
        zm[:, warm] = (mw - mw.mean(1, keepdims=True)) / (mw.std(1, keepdims=True) + 1e-9)
        zm[:, ~warm] = zm[:, warm].min(1, keepdims=True)
        S = (1.0 - w) * zm + w * L.zscore_rows(_snap(obs @ B["W"]))
        return S - gamma * np.log(freq + 1.0)[None, :] if gamma else S
    if isinstance(B, tuple):     # Mult-VAE state
        S = N.score_multvae(B, obs)
        return L.zscore_rows(S) - (gamma * np.log(freq + 1.0)[None, :] if gamma else 0)
    S = np.tile(B, (len(obs), 1)) if B.ndim == 1 else obs @ B
    S = L.zscore_rows(_snap(S))
    return S - gamma * np.log(freq + 1.0)[None, :] if gamma else S


def hier_score(B, obs, freq):
    return obs @ B + 1e-3 * np.log1p(freq)[None, :]


# ------------------------------------------------------------------ protocol plumbing
def split(proto, seed):
    if proto == "P5":
        ds = C.data()
        return P2.p5(ds.X, ds.techs, seed)
    if proto == "P4":
        return PR.p4(C.data().X, seed)
    if proto == "P6":
        ds = C.data()
        return P2.p6(ds.X, ds.techs, seed)
    return C.split(proto, seed)


TIE_PERM_SEED = 20261129


def tie_perm(n):
    return np.random.default_rng(TIE_PERM_SEED).permutation(n)


def ev(S, fold, freq, per=False):
    """Metrics on all targets, and with a target mask also on cold targets in the mixed ranking (cold_*) and with
    the cold items ranked among themselves (coldonly_*). per=True also returns per-report arrays.
    Ties (v2, 2026-11-29, before the freeze). The item columns are in ATT&CK ID order, and ID order follows age and
    so frequency (Spearman -0.36 with the full-data counts). A stable sort in that order gave tied items an
    older-first ranking that no model was given (P4 dev, rp3b with all cold scores tied, cold-only R@10 0.429 against
    a random 0.167). Recall, tail recall and NDCG therefore use ties='expected' (the exact expectation over a random
    order inside each tie group, src/eval/metrics.py), which does not depend on the column order. One fixed random
    permutation instead was tried first and dropped, since P5 has the same 79 cold items in every seed and one draw
    of their order then moves all seeds together (rp3b cold-only R@10 0.028 against a random 0.127). The columns are
    still permuted by TIE_PERM_SEED so that the descriptive Cov@20 and AvgPop@20, which need one concrete top 20, do
    not follow ID order either."""
    out, arrs = {}, {}
    pi = tie_perm(S.shape[1])
    S = np.asarray(S)[:, pi]
    freq = np.asarray(freq)[pi]
    tm = getattr(fold, "target_mask", None)
    tm = None if tm is None else np.asarray(tm)[pi]
    fold = PR.Fold(fold.obs[:, pi], fold.hid[:, pi], fold.rows, tm)
    full = PR.Fold(fold.obs, fold.hid, fold.rows)
    r = M.evaluate(S, full, freq, ties="expected", per_report=per)
    out.update({k: r[k] for k in r if not k.startswith("per_") and k != "rows"})
    if per:
        arrs.update({"rows": r["rows"], **{k: v for k, v in r["per_report"].items()}})
    if tm is not None and (fold.hid[:, tm].sum() > 0):
        rc = M.evaluate(S, fold, freq, ties="expected", per_report=per)
        out.update({"cold_" + k: rc[k] for k in ("R@10", "R@20", "R@50", "NDCG@20", "n_reports")})
        # cold-only ranking. rank the cold items among themselves (knowledge transfer without calibration)
        So = np.array(S, dtype=np.float64, copy=True)
        So[:, ~tm] = -np.inf
        ro = M.evaluate(So, fold, freq, ties="expected", per_report=per)
        out.update({"coldonly_R@10": ro["R@10"], "coldonly_NDCG@20": ro["NDCG@20"]})
        if per:
            arrs.update({"cold_rows": rc["rows"], "cold_R@20": rc["per_report"]["R@20"],
                         "cold_R@10": rc["per_report"]["R@10"], "coldonly_R@10": ro["per_report"]["R@10"],
                         "coldonly_NDCG@20": ro["per_report"]["NDCG@20"]})
    if per:
        out.pop("per_report", None)
        return out, arrs
    return out


def select(rows, cold):
    best = max(rows, key=lambda r: r["val"]["R@20"])
    ok = [r for r in rows if r["val"]["R@20"] >= best["val"]["R@20"] - C.TAIL_LOSS]
    sel = {"overall": best["hp"]}
    tl = [r for r in ok if np.isfinite(r["val"]["tailR@20<20"])]
    sel["tail"] = max(tl, key=lambda r: (r["val"]["tailR@20<20"], r["val"]["R@20"]))["hp"] if tl else best["hp"]
    if cold:
        sel["cold"] = max(ok, key=lambda r: (r["val"]["cold_R@20"], r["val"]["R@20"]))["hp"]
    return sel


KB = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0]


def cal_spec(name, proto, seed):
    """'<base>+cal'. Warm hyperparameters fixed to the base model's P1 overall selection of the same seed; only
    the cold-column multiplier kb (applied to columns never observed in the fit matrix) is searched, on the P4
    validation fold. On P5, kb is taken from the P4 selection of the same seed (no P5 tuning), mirroring v1 E5."""
    base = name[:-4]
    hp0 = _selected("P1", seed, base)
    _, bfit = spec(base)
    g = [{**hp0, "kb": k} for k in KB]     # on P5 the cold choice is the P4 one (run() handles it)

    def fit(X, hp):
        B = np.array(bfit(X, {k: v for k, v in hp.items() if k != "kb"}), dtype=np.float64, copy=True)
        miss = X.sum(0) == 0
        B[:, miss] *= hp["kb"]
        return B
    return g, fit


PROP_PRIOR = {"krease_th": lambda X: mix({"txt": 1, "hier": 1}), "kplae_nnls": lambda X: mix(nnls_weights(X)[0]),
              "kplae_uni": lambda X: mix({r: 1 for r in RELS}), "rp3b_kth": lambda X: mix({"txt": 1, "hier": 1}),
              "rp3b_kall": lambda X: mix({r: 1 for r in RELS}), "ease": lambda X: mix({"txt": 1, "hier": 1}),
              "rp3b": lambda X: mix({"txt": 1, "hier": 1}), "edlae": lambda X: mix({"txt": 1, "hier": 1})}
ALPHA = [0.1, 0.3, 1.0, 3.0, 10.0]


def prop_spec(name, proto, seed):
    """'<base>+prop'. v1 E5 cold extension (src/models/linear.py cold_columns, form prop) on any base. A column never
    observed in the fit matrix becomes alpha times the knowledge-weighted average of the warm columns (2-hop.
    observed technique -> learned collaborative weight -> knowledge neighbour). Warm hyperparameters from the
    base's P1 overall selection, alpha on P4 validation (cold criterion), P5 reuses the P4 alpha."""
    base = name[:-5]
    hp0 = _selected("P1", seed, base)
    _, bfit = spec(base)
    g = [{**hp0, "alpha_c": a} for a in ALPHA]

    def fit(X, hp):
        B = np.array(bfit(X, {k: v for k, v in hp.items() if k != "alpha_c"}), dtype=np.float64, copy=True)
        return L.cold_columns(B, PROP_PRIOR[base](X), X.sum(0) == 0, "prop", hp["alpha_c"])
    return g, fit


def run(proto, seed, name):
    assert seed in MODE["seeds"], f"{MODE['name']} mode allows seeds {MODE['seeds']} only"
    out_dir = MODE["out"]
    s = split(proto, seed)
    SEED[0] = seed
    g, fit = (cal_spec(name, proto, seed) if name.endswith("+cal") else
              prop_spec(name, proto, seed) if name.endswith("+prop") else
              route_spec(name, proto, seed) if name == "route" else
              multvae_spec(proto, seed) if name == "multvae" and proto in ("P4", "P5", "P6") else spec(name))
    # P4 and P6 tune the cold criterion on their validation cold targets (simulated cold). P5 validation has no
    # new techniques (strict_val), so its cold criterion is the P4 cold choice of the same seed and model
    # (pre-specified), and cold_p6 the P6 one (frequency-matched simulation).
    cold_val = proto in ("P4", "P6")
    t0 = time.time()
    rows, cache = [], {}
    f_tr = s.Xtr.sum(0)
    for hp in g:
        key = json.dumps({k: v for k, v in hp.items() if k not in SCORE_ONLY}, sort_keys=True)
        if key not in cache:
            cache = {key: fit(s.Xtr, hp)}
        S = _score(name, cache[key], s.val.obs, f_tr, hp)
        rows.append({"hp": hp, "val": ev(S, s.val, f_tr)})
    sel = select(rows, cold_val)
    if proto == "P5":
        for src_p, crit in (("P4", "cold"), ("P6", "cold_p6")):
            f = out_dir / src_p / f"seed{seed}" / f"{name}.json"
            if MODE["name"] == "test" and not f.exists():
                raise FileNotFoundError(f"P5 needs the {src_p} result of {name} seed {seed} first")
            if f.exists():
                hc = json.loads(f.read_text())["selected"].get("cold")
                if hc is not None:
                    assert hc in g, f"{src_p} cold choice {hc} not in the P5 grid of {name}"
                    sel[crit] = hc
    test, arrays = {}, {}
    f_fit = s.Xfit.sum(0)
    fits = {}
    for crit, hp in sel.items():
        key = json.dumps({k: v for k, v in hp.items() if k not in SCORE_ONLY}, sort_keys=True)
        if key not in fits:
            fits = {key: fit(s.Xfit, hp)}
        S = _score(name, fits[key], s.test.obs, f_fit, hp)
        if MODE["name"] == "test":
            m, arrays[crit] = ev(S, s.test, f_fit, per=True)
        else:
            m = ev(S, s.test, f_fit)
        test[crit] = {"hp": hp, **m}
    extra = {}
    if name in ("kplae_nnls", "content_nnls"):
        w, r2 = nnls_weights(s.Xfit)
        extra = {"nnls_fit": {"weights": w, "r2": r2}}
    out = {"protocol": proto, "seed": seed, "model": name, "mode": MODE["name"], "n_cfg": len(g), "selected": sel,
           "test": test, "grid": rows, "seconds": round(time.time() - t0, 1), "git": C.git_rev(), **extra}
    C.jdump(out, out_dir / proto / f"seed{seed}" / f"{name}.json")
    for crit, a in arrays.items():
        f = out_dir.parent / "runs" / proto / f"seed{seed}" / f"{name}__{crit}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **{k.replace("<", "lt"): np.asarray(v) for k, v in a.items()})
    return out


def _score(name, B, obs, freq, hp):
    if name == "hier_rule":
        return hier_score(B, obs, freq)
    return score(B, obs, freq, hp.get("gamma", 0), hp.get("w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True, choices=["P1", "P2", "P4", "P5", "P6"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEV))
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--device", default="/CPU:0")
    a = ap.parse_args()
    DEVICE[0] = a.device
    for seed in a.seeds:
        for m in a.models:
            o = run(a.protocol, seed, m)
            t = o["test"]
            line = " ".join(f"{c}:R20={v['R@20']:.3f}/rare={v['tailR@20<20']:.3f}"
                            + (f"/cold={v['cold_R@20']:.3f}" if "cold_R@20" in v else "") for c, v in t.items())
            print(f"{a.protocol} s{seed} {m:13s} {o['n_cfg']:3d}cfg {o['seconds']:6.1f}s {line}", flush=True)
