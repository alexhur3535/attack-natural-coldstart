"""Development of the directional (tactic-order) prior. DEV SEEDS 0-2, VALIDATION FOLDS ONLY.

P_dir = (P * W) rescaled so every row keeps the row mass of P,  W_ij = 1 if pos(j) >= pos(i) (or > for 'strict'), else alpha
pos(t) = index of the technique's earliest tactic in ATT&CK matrix order (same rule as P3).
Techniques without a tactic keep W = 1 in their row and column.
alpha = 1 gives P back (KR-EASE).

Two tuning modes per protocol and seed
  nested  (lam, mu, gamma) from the KR-EASE validation selection, only alpha varies
  joint   full KR-EASE grid for every alpha (budget x4, reported for reference)
Also prints the prior flow from early-tactic rows to late-tactic columns (split independent).

usage. bin/py src/eval/dir_dev.py --protocols P3 P1 --seeds 0 1 2
writes results/dev/dir_dev.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.models import linear as L  # noqa: E402
from src.models import registry  # noqa: E402


def tactic_pos():
    ds, att = C.data(), C.attack()
    pos = {t: i for i, t in enumerate(att.tactic_order)}
    out = np.full(len(ds.techs), -1)
    for j, t in enumerate(ds.techs):
        p = [pos[x] for x in att.tactics(t) if x in pos]
        if p:
            out[j] = min(p)
    return out


def directional(P, pos, alpha, strict=False):
    known = pos >= 0
    fwd = (pos[None, :] > pos[:, None]) if strict else (pos[None, :] >= pos[:, None])
    W = np.where(fwd, 1.0, alpha)
    W[~known, :] = 1.0
    W[:, ~known] = 1.0
    Q = P * W
    s = Q.sum(1, keepdims=True)
    # keep the row mass of P (rows of P sum to 0.5 when a technique has no sibling in K_hier)
    return np.divide(Q * P.sum(1, keepdims=True), s, out=np.zeros_like(Q), where=s > 0)


def flow(P, early):
    e = P[early]
    tot = e.sum()
    return float(e[:, ~early].sum() / tot) if tot else float("nan")


ap = argparse.ArgumentParser()
ap.add_argument("--protocols", nargs="+", default=["P3", "P1"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0])
a = ap.parse_args()
assert all(s in C.DEV_SEEDS for s in a.seeds), "development uses dev seeds only"

P0 = C.priors(None, ["th"])["th"]
pos = tactic_pos()
early = C.early()
variants = [(v, al) for v in ("incl", "strict") for al in a.alphas if not (al == 1.0 and v == "strict")]
Pv = {(v, al): directional(P0, pos, al, v == "strict") for v, al in variants}
out = {"n_no_tactic": int((pos < 0).sum()),
       "flow_early_to_late": {f"{v}_a{al}": flow(P, early) for (v, al), P in Pv.items()}}
print("prior flow early rows -> late columns", out["flow_early_to_late"], flush=True)

grid = registry.build({"th": P0})["krease_th"].grid
res = []
for proto in a.protocols:
    for seed in a.seeds:
        s = C.split(proto, seed)
        freq = s.Xtr.sum(0)
        excl, ties = C.eval_modes(proto)[0]

        def run(P, hps):
            rows, cache = [], {}
            for hp in hps:
                key = (hp["lam"], hp["mu"])
                if key not in cache:
                    cache = {key: L.fit_krease(s.Xtr, hp["lam"], hp["mu"], P)}
                S = L.score(s.val.obs, cache[key], freq, hp.get("gamma", 0.0))
                r = M.evaluate(S, s.val, freq, exclude_obs=excl, ties=ties)
                rows.append({"hp": hp, "val": {k: r[k] for k in ("R@20", "tailR@20<20")}})
            return rows

        base = run(P0, grid)
        sel = C.select(base)
        for (v, al), P in Pv.items():
            joint = run(P, grid) if al != 1.0 else base
            jsel = C.select(joint)
            for crit in ("overall", "tail"):
                hp = sel[crit]
                nested = run(P, [hp])[0]["val"]
                jr = next(r for r in joint if r["hp"] == jsel[crit])["val"]
                rec = dict(protocol=proto, seed=seed, variant=v, alpha=al, crit=crit,
                           nested=nested, joint=jr, joint_hp=jsel[crit], kr_hp=hp)
                res.append(rec)
                print(f"{proto} s{seed} {v:6s} a={al:<4} {crit:7s} nested R {nested['R@20']:.4f} "
                      f"tail {nested['tailR@20<20']:.4f} | joint R {jr['R@20']:.4f} tail {jr['tailR@20<20']:.4f}",
                      flush=True)
out["runs"] = res
C.jdump(out, C.ROOT / "results" / "dev" / "dir_dev.json")
