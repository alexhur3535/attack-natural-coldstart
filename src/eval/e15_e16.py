"""E15 (shuffled prior) and E16 (P3R random-mask control) tables from locked test runs (post hoc,
pre-registered 2026-11-21). No tuning or selection here.

E15. per protocol (P1, P2) and criterion. krease_th, krease_thshuf0..2, the per-report mean of the three draws
     ('shuf_mean'), krease_txt, krease_hier, ease_mr, ease. Metrics R@20, rare R@20, rare<5 R@20 and F2 rare
     R@20 (E13 definition, PC and SIB targets dropped). Pairs krease_th vs each draw and vs shuf_mean, Holm
     within protocol x criterion x metric.
E16. P3R vs P3 vs P1. krease_th - ease on rare R@20 per protocol (paired bootstrap), reachability of hidden
     rare targets and knowledge-only obs @ P_th on P3R test (no model).

usage. bin/py src/eval/e15_e16.py
writes results/tables/E15_shuffle.csv, E15_shuffle_pairs.csv, E16_p3r.csv
"""
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import stats as ST  # noqa: E402

SEEDS = list(C.TEST_SEEDS)
T = C.ROOT / "results" / "tables"
ds = C.data()
base = np.array([t.split(".")[0] for t in ds.techs])
KEYS = ["R@20", "tailR@20<20", "tailR@20<5"]


def f2(proto, seed, z, s):
    """rare R@20 with targets that share a base ID with an observed technique dropped (E13 F2)."""
    rare = s.Xfit.sum(0) < 20
    top = z["top50_excl"].astype(int)[:, :20]
    out = np.full(len(s.test.rows), np.nan)
    for i in range(len(s.test.rows)):
        ob = set(base[np.flatnonzero(s.test.obs[i] > 0)])
        keep = [j for j in np.flatnonzero((s.test.hid[i] > 0) & rare) if base[j] not in ob]
        if keep:
            out[i] = np.isin(keep, top[i]).mean()
    return out


def load(proto, m, crit, with_f2=True):
    d = {k: [] for k in KEYS + ["F2"]}
    for seed in SEEDS:
        s = C.split(proto, seed)
        z = np.load(C.RUNS / proto / f"seed{seed}" / f"{m}__{crit}.npz")
        assert np.array_equal(z["fold_rows"], s.test.rows)
        for k in KEYS:
            d[k].append(z[f"excl/{k}"])
        if with_f2:
            d["F2"].append(f2(proto, seed, z, s))
    return d


def fmt(d):
    r = {}
    for k, v in d.items():
        if v:
            e, lo, hi = ST.bootstrap_ci(v)
            r[k] = f"{e:.4f}"
            r[k + "_ci"] = f"[{lo:.4f}, {hi:.4f}]"
    return r


# ---------- E15
rows, prs = [], []
for proto in ("P1", "P2"):
    for crit in ("overall", "tail"):
        runs = {m: load(proto, m, crit) for m in ["krease_th", "krease_thshuf0", "krease_thshuf1", "krease_thshuf2",
                                                   "krease_txt", "krease_hier", "ease_mr"]}
        runs["ease"] = load(proto, "ease", "overall")
        runs["shuf_mean"] = {k: [np.nanmean(np.vstack([runs[f"krease_thshuf{r}"][k][i] for r in range(3)]), 0)
                                 for i in range(len(SEEDS))] for k in KEYS + ["F2"]}
        for m, d in runs.items():
            rows.append({"protocol": proto, "criterion": crit, "model": m, **fmt(d)})
        for k in KEYS + ["F2"]:
            res = [(b, *ST.paired_bootstrap(runs["krease_th"][k], runs[b][k]),
                    sum(np.nanmean(x) > np.nanmean(y) for x, y in zip(runs["krease_th"][k], runs[b][k])))
                   for b in ("krease_thshuf0", "krease_thshuf1", "krease_thshuf2", "shuf_mean")]
            adj = ST.holm([r[4] for r in res])
            for r, p in zip(res, adj):
                prs.append({"protocol": proto, "criterion": crit, "metric": k, "a": "krease_th", "b": r[0],
                            "diff": f"{r[1]:+.4f}", "lo": f"{r[2]:+.4f}", "hi": f"{r[3]:+.4f}", "p": f"{r[4]:.3f}",
                            "holm_p": f"{p:.3f}", "seeds_a_gt_b": f"{r[5]}/{len(SEEDS)}"})
        print(proto, crit, "done", flush=True)
for name, data in (("E15_shuffle.csv", rows), ("E15_shuffle_pairs.csv", prs)):
    keys = list(dict.fromkeys(k for r in data for k in r))
    with open(T / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(data)

# ---------- E16
out = []
gain_reps = {}
for proto in ("P1", "P3", "P3R"):
    for crit in ("overall", "tail"):
        kr, ea = load(proto, "krease_th", crit, False), load(proto, "ease", "overall", False)
        for k in ("R@20", "tailR@20<20"):
            e, lo, hi, p = ST.paired_bootstrap(kr[k], ea[k])
            out.append({"protocol": proto, "row": f"krease_th@{crit} - ease", "metric": k, "value": f"{e:+.4f}",
                        "lo": f"{lo:+.4f}", "hi": f"{hi:+.4f}", "p": f"{p:.3f}",
                        "kr": f"{np.mean([np.nanmean(x) for x in kr[k]]):.4f}",
                        "ease": f"{np.mean([np.nanmean(x) for x in ea[k]]):.4f}"})
for proto in ("P3R",):
    hs, ns, ko = 0, 0, {k: [] for k in KEYS}
    for seed in SEEDS:
        s = C.split(proto, seed)
        freq = s.Xfit.sum(0)
        P = C.priors(s, ["th"])["th"]
        tgt = (s.test.hid > 0) & (freq < 20)[None, :]
        hs += int((tgt & ((s.test.obs @ P) > 0)).sum())
        ns += int(tgt.sum())
        r = M.evaluate(s.test.obs @ P, s.test, freq, exclude_obs=True, ties="stable", per_report=True)
        for k in KEYS:
            ko[k].append(r["per_report"][k])
        with open(C.AUDIT, "a") as f:
            f.write(json.dumps({"event": "analysis", "time": datetime.now(timezone.utc).isoformat(),
                                "protocol": proto, "seed": seed, "name": "E16 reachability and knowledge-only",
                                "git": C.git_rev(), "git_dirty": C.git_dirty(), "post_hoc": True,
                                "text": "P3R test fold, no model selection"}) + "\n")
    out.append({"protocol": proto, "row": "reach", "metric": "share", "value": f"{hs / ns:.4f}",
                "lo": "", "hi": "", "p": "", "kr": f"{hs}/{ns}", "ease": ""})
    for k in KEYS:
        e, lo, hi = ST.bootstrap_ci(ko[k])
        out.append({"protocol": proto, "row": "knowledge_only_th", "metric": k, "value": f"{e:.4f}",
                    "lo": f"{lo:.4f}", "hi": f"{hi:.4f}", "p": "", "kr": "", "ease": ""})
with open(T / "E16_p3r.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for r in out:
    print(r)
