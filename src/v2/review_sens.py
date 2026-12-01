"""v2c B. Sensitivity of the knowledge results to how the six relation matrices are built (post hoc, prompted by an
automated external review, 2026-12-01, registered in freeze_v2c before any test-seed run).

Frozen construction (src/v2/dev.py rel_mats). Each relation keeps its 50 largest entries per row (ties at the cut
resolved by argsort order) and is row-normalised. Variants.
  k50        the frozen construction, recomputed here as a check (must equal the stored KD5 values)
  k20, k100  top 20 or top 100 per row, row-normalised
  kall       no truncation, row-normalised
  k50ties    top 50 with every entry tied with the 50th value kept, row-normalised (no arbitrary cut among ties)
  k50glob    top 50, then the whole relation divided by its mean nonzero row sum instead of per-row normalisation
             (average mass kept, per-row equalisation removed. RP3beta-K's knowledge step is then not row-stochastic)

Models kplae_uni and rp3b_kall at their frozen validation selection (no reselection, as KD5 in src/v2/attrib.py).
P1 overall and tail criteria (v_all only), P4 cold (v_all only), P6 and P5 cold with all 64 relation subsets, so the
Shapley values of KD5 can be recomputed under every variant.

usage. bin/py src/v2/review_sens.py --mode test --seeds 20
       -> results/v2/review_sens/<variant>/<P>_seed<s>_<model>_<crit>.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval import common as C  # noqa: E402
from src.knowledge import matrices as KM  # noqa: E402
from src.v2 import attrib as A  # noqa: E402
from src.v2 import dev as D  # noqa: E402
from src.v2 import run_test_v2 as RT  # noqa: E402

VARIANTS = ("k50", "k20", "k100", "kall", "k50ties", "k50glob")
OUT = ROOT / "results" / "v2" / "review_sens"
JOBS = [("P1", "overall", False), ("P1", "tail", False), ("P4", "cold", False), ("P6", "cold", True),
        ("P5", "cold", True)]


@lru_cache(maxsize=1)
def raw_mats():
    mats, _ = C.base_mats()
    mats = {**mats, "emb": KM.k_emb(C.data().techs, C.EMB_PATH)}
    return {r: np.asarray(mats[r], dtype=np.float64) for r in D.RELS}


def rownorm(K):
    s = K.sum(1, keepdims=True)
    return np.divide(K, s, out=np.zeros_like(K), where=s > 0)


def topk_ties(K, k):
    K = K.copy()
    for i in range(len(K)):
        if (K[i] > 0).sum() > k:
            cut = np.sort(K[i])[-k]
            K[i, K[i] < cut] = 0
    return K


@lru_cache(maxsize=None)
def rel(variant):
    out = {}
    for r, K in raw_mats().items():
        if variant == "k50":
            M = KM.topk_rownorm(K, 50)
        elif variant in ("k20", "k100"):
            M = KM.topk_rownorm(K, int(variant[1:]))
        elif variant == "kall":
            M = rownorm(K)
        elif variant == "k50ties":
            M = rownorm(topk_ties(K, 50))
        elif variant == "k50glob":
            T = np.where(KM.topk_rownorm(K, 50) > 0, K, 0.0)                   # top 50 support, raw values
            rs = T.sum(1)
            M = T / rs[rs > 0].mean()
        else:
            raise KeyError(variant)
        out[r] = M
    return out


def prior(variant, S):
    if not S:
        return np.zeros_like(raw_mats()["txt"])
    return sum(rel(variant)[r] for r in S) / len(S)


def run(mode, variant, proto, seed, name, crit, subsets):
    res_dir = C.ROOT / "results" / "v2" / mode
    sel = json.loads((res_dir / proto / f"seed{seed}" / f"{name}.json").read_text())["selected"]
    hp = sel[crit]
    s = D.split(proto, seed)
    f_fit = s.Xfit.sum(0)
    rels = list(D.RELS)
    sets = ([S for k in range(len(rels) + 1) for S in itertools.combinations(rels, k)] if subsets else [tuple(rels)])
    v = {k: {} for k in A.KEYS}
    for S in sets:
        B = A.fit(name, s.Xfit, hp, prior(variant, S))
        m = D.ev(D.score(B, s.test.obs, f_fit, hp.get("gamma", 0)), s.test, f_fit)
        for key in A.KEYS:
            v[key][frozenset(S)] = m.get(key, float("nan"))
    full = frozenset(rels)
    out = {"variant": variant, "protocol": proto, "seed": seed, "model": name, "criterion": crit, "hp": hp,
           "mode": mode, "v_all": {k: v[k][full] for k in A.KEYS}}
    if subsets:
        out["v_none"] = {k: v[k][frozenset()] for k in A.KEYS}
        out["shapley"] = {k: A.shapley(v[k], rels) for k in A.KEYS}
        out["single"] = {k: {r: v[k][frozenset([r])] - v[k][frozenset()] for r in rels} for k in A.KEYS}
    C.jdump(out, OUT / mode / variant / f"{proto}_seed{seed}_{name}_{crit}.json")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "test"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    a = ap.parse_args()
    if a.mode == "test":
        assert set(a.seeds) <= set(RT.TEST_SEEDS)
        from src.v2 import review_v2c as RV
        RV.check()
    else:
        assert set(a.seeds) <= set(D.DEV)
    for seed in a.seeds:
        for variant in a.variants:
            for proto, crit, subsets in JOBS:
                for name in A.MODELS:
                    o = run(a.mode, variant, proto, seed, name, crit, subsets)
                    if a.mode == "test":
                        RT.append({"event": "test_v2c", "protocol": proto, "seed": seed, "model": name,
                                   "variant": variant, "criterion": crit, "post_hoc": True,
                                   "text": "relation construction sensitivity, frozen selection",
                                   "v_all": o["v_all"]})
                    va = o["v_all"]
                    print(variant, proto, seed, name, crit, " ".join(f"{k}={va[k]:.4f}" for k in A.KEYS
                                                                     if np.isfinite(va[k])), flush=True)
