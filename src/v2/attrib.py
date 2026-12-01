"""v2 KD5. Relation attribution. Shapley values of the six ATT&CK relations (txt, hier, tac, dc, mit, emb) for the
prediction quality of a knowledge model whose hyperparameters stay fixed at its validation selection.

For a relation subset S the prior is the uniform mix of the relations in S (S empty gives P = 0). The model is
refitted on the fit matrix with P_S and scored on the evaluation fold. v(S) is a metric (R@20, rare R@20, cold-only
R@10, mixed cold R@20). phi_r = sum over S not containing r of |S|! (n - |S| - 1)! / n! (v(S + r) - v(S)).
Leave-one-relation-out is v(all) - v(all - r) and comes from the same 64 fits.

Models. kplae_uni (KP-LAE with uniform weights, the analysis tool) and rp3b_kall (RP3beta-K, the knowledge step of
the route recipe). The hyperparameters are the model's own selection for the protocol (criteria overall and tail, on
P4, P6 and P5 also cold, the P5 cold choice being the P4 one). No selection happens here.

usage. bin/py src/v2/attrib.py --mode dev --protocols P1 P5 --seeds 0 1 2
       -> results/v2/<mode>_attrib/<P>_seed<s>_<model>_<crit>.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.v2 import baselines as BL  # noqa: E402
from src.v2 import dev as D  # noqa: E402
from src.v2 import kplae as K  # noqa: E402

KEYS = ("R@20", "tailR@20<20", "coldonly_R@10", "cold_R@20")
MODELS = ("kplae_uni", "rp3b_kall")


def fit(name, X, hp, P):
    if name == "kplae_uni":
        return K.solve(X.T @ X, hp["lam"], mu=hp["mu"] * K.gate(X.sum(0), hp["g"]), P=P)
    if name == "rp3b_kall":
        return BL.rp3beta_k(X, P, hp["alpha"], hp["beta"], hp["rho"])
    raise KeyError(name)


def prior(S):
    if not S:
        return np.zeros_like(D.rel_mats()["txt"])
    return D.mix({r: 1 for r in S})


def shapley(v, rels):
    n = len(rels)
    phi = {}
    for r in rels:
        tot = 0.0
        others = [x for x in rels if x != r]
        for k in range(n):
            wgt = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for S in itertools.combinations(others, k):
                a, b = v[frozenset(S) | {r}], v[frozenset(S)]
                if np.isfinite(a) and np.isfinite(b):
                    tot += wgt * (a - b)
        phi[r] = tot
    return phi


def run(mode, proto, seed, name, crit):
    res_dir = C.ROOT / "results" / "v2" / mode
    sel = json.loads((res_dir / proto / f"seed{seed}" / f"{name}.json").read_text())["selected"]
    if crit not in sel:
        return None
    hp = sel[crit]
    s = D.split(proto, seed)
    f_fit = s.Xfit.sum(0)
    v = {k: {} for k in KEYS}
    rels = list(D.RELS)
    for k in range(len(rels) + 1):
        for S in itertools.combinations(rels, k):
            B = fit(name, s.Xfit, hp, prior(S))
            m = D.ev(D.score(B, s.test.obs, f_fit, hp.get("gamma", 0)), s.test, f_fit)
            for key in KEYS:
                v[key][frozenset(S)] = m.get(key, float("nan"))
    full = frozenset(rels)
    out = {"protocol": proto, "seed": seed, "model": name, "criterion": crit, "hp": hp, "mode": mode,
           "v_all": {k: v[k][full] for k in KEYS}, "v_none": {k: v[k][frozenset()] for k in KEYS},
           "shapley": {k: shapley(v[k], rels) for k in KEYS},
           "loro": {k: {r: v[k][full] - v[k][full - {r}] for r in rels} for k in KEYS},
           "single": {k: {r: v[k][frozenset([r])] - v[k][frozenset()] for r in rels} for k in KEYS}}
    f = C.ROOT / "results" / "v2" / f"{mode}_attrib" / f"{proto}_seed{seed}_{name}_{crit}.json"
    C.jdump(out, f)
    if mode == "test":     # analysis on the test fold with the frozen selection, logged like a test run
        from src.v2 import run_test_v2 as RT
        RT.append({"event": "analysis_v2", "name": "KD5 relation Shapley", "protocol": proto, "seed": seed,
                   "model": name, "criterion": crit, "post_hoc": False, "text": "fixed validation selection"})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "test"], required=True)
    ap.add_argument("--protocols", nargs="+", default=["P1", "P5"])
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    a = ap.parse_args()
    if a.mode == "dev":
        assert set(a.seeds) <= set(D.DEV)
    else:
        assert set(a.seeds) <= set(range(20, 25))
    for p in a.protocols:
        for seed in a.seeds:
            for name in MODELS:
                for crit in (("overall", "tail", "cold") if p in ("P4", "P5", "P6") else ("overall", "tail")):
                    o = run(a.mode, p, seed, name, crit)
                    if o:
                        sh = o["shapley"]
                        print(p, seed, name, crit, " ".join(
                            f"{k}:" + ",".join(f"{r}={sh[k][r]:+.4f}" for r in D.RELS) for k in KEYS
                            if np.isfinite(o["v_all"][k])), flush=True)
