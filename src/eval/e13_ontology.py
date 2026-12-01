"""E13. Ontology-aware evaluation of locked runs (post hoc, pre-registered 2026-11-21 in the audit log).

Hidden rare target j (Xfit freq < 20) of test report u is classed against the observed set O_u.
  PC   some observed o is the parent of j or a child of j (base-ID relation, e.g. T1596 vs T1596.005)
  SIB  not PC, and some observed o != j shares the base ID with j (e.g. T1596.001 vs T1596.005)
  UNR  otherwise
Metrics from the saved top50_excl lists (no refit, no tuning)
  hit20_<cls>  target-level hit@20 per class (pooled over seeds, also per seed for the bootstrap)
  F1   rare R@20 with PC targets dropped from the target set (ranking unchanged)
  F2   rare R@20 with PC and SIB targets dropped (ranking unchanged)
  F1m, F2m  as F1, F2, with the dropped targets also removed from the candidate list
Paired bootstrap (1,000, seed-stratified), Holm within protocol x metric.

usage. bin/py src/eval/e13_ontology.py
writes results/tables/E13_ontology.csv, E13_ontology_pairs.csv, E13_cases.csv, E13_composition.csv
"""
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.eval import stats as ST  # noqa: E402

SEEDS = list(C.TEST_SEEDS)
T = C.ROOT / "results" / "tables"
BASE_MODELS = ["pop", "iknn", "tie_wals", "wmf", "bpr", "multvae", "lightgcn", "ease", "ease_pop", "ease_mr",
               "fusion_th", "krease_th", "krease_txt", "krease_hier"]
RUNS = {p: [(m, "overall") for m in BASE_MODELS if p != "P3" or m not in ("krease_txt", "krease_hier")]
        + [("krease_th", "tail")] for p in ("P1", "P2", "P3")}
PAIRS = [(("krease_th", "overall"), ("ease", "overall")), (("krease_th", "overall"), ("multvae", "overall")),
         (("krease_th", "overall"), ("iknn", "overall")), (("krease_th", "overall"), ("lightgcn", "overall")),
         (("krease_th", "overall"), ("fusion_th", "overall")), (("krease_th", "tail"), ("multvae", "overall"))]
FILTERS = ["all", "F1", "F2", "F1m", "F2m"]
CLASSES = ["PC", "SIB", "UNR"]

ds = C.data()
techs = ds.techs
base = np.array([t.split(".")[0] for t in techs])
is_sub = np.array(["." in t for t in techs])


def classify(obs_idx, j):
    """PC, SIB or UNR of target j against observed technique indices."""
    bj = base[j]
    same = [o for o in obs_idx if base[o] == bj and o != j]
    if not same:
        return "UNR"
    if any(is_sub[j] != is_sub[o] for o in same):   # one is the base technique, the other its sub-technique
        return "PC"
    return "SIB"


def name(m, c):
    return m if c == "overall" else f"{m}@{c}"


per = {}      # (proto, run name) -> {metric: [per-seed per-report arrays]}
hits = {}     # (proto, run name, class) -> [per-seed (hit count, target count)]
comp = []     # composition rows
for proto in ("P1", "P2", "P3"):
    for seed in SEEDS:
        s = C.split(proto, seed)
        freq = s.Xfit.sum(0)
        rare = freq < 20
        nrep = len(s.test.rows)
        cls = np.full(s.test.hid.shape, "", dtype=object)
        cnt = {c: 0 for c in CLASSES}
        for i in range(nrep):
            obs = np.flatnonzero(s.test.obs[i] > 0)
            for j in np.flatnonzero((s.test.hid[i] > 0) & rare):
                cls[i, j] = classify(obs, j)
                cnt[cls[i, j]] += 1
        comp.append({"protocol": proto, "seed": seed, **cnt, "rare_targets": sum(cnt.values())})
        drop = {"all": set(), "F1": {"PC"}, "F2": {"PC", "SIB"}}
        for m, c in RUNS[proto]:
            z = np.load(C.RUNS / proto / f"seed{seed}" / f"{m}__{c}.npz")
            assert np.array_equal(z["fold_rows"], s.test.rows), (proto, seed, m)
            top = z["top50_excl"].astype(int)
            out = {f: np.full(nrep, np.nan) for f in FILTERS}
            hc = {k: [0, 0] for k in CLASSES}
            for i in range(nrep):
                tg = {int(j): cls[i, j] for j in np.flatnonzero(cls[i] != "")}
                if not tg:
                    continue
                t20 = set(top[i, :20].tolist())
                for j, k in tg.items():
                    hc[k][0] += j in t20
                    hc[k][1] += 1
                for f in FILTERS:
                    d = drop[f.rstrip("m")] if f != "all" else set()
                    keep = [j for j, k in tg.items() if k not in d]
                    if not keep:
                        continue
                    if f.endswith("m"):
                        gone = {j for j, k in tg.items() if k in d}
                        lst = [x for x in top[i].tolist() if x not in gone][:20]
                        assert len(lst) == 20
                        tt = set(lst)
                    else:
                        tt = t20
                    out[f][i] = sum(j in tt for j in keep) / len(keep)
            key = (proto, name(m, c))
            for f in FILTERS:
                per.setdefault(key, {}).setdefault(f, []).append(out[f])
            for k in CLASSES:
                hits.setdefault((proto, name(m, c), k), []).append(tuple(hc[k]))
            if m == "krease_th" and c == "overall":   # sanity. unfiltered value equals the saved tail recall
                ref = z["excl/tailR@20<20"]
                assert np.allclose(np.nan_to_num(ref, nan=-1), np.nan_to_num(out["all"], nan=-1)), (proto, seed)
        with open(C.AUDIT, "a") as f:
            f.write(json.dumps({"event": "analysis", "time": datetime.now(timezone.utc).isoformat(),
                                "protocol": proto, "seed": seed, "name": "E13 ontology-aware evaluation",
                                "git": C.git_rev(), "git_dirty": C.git_dirty(), "post_hoc": True,
                                "text": "saved top-50 lists of locked runs, no model selection"}) + "\n")
    print(proto, "done", flush=True)

rows = []
for (proto, nm), d in per.items():
    r = {"protocol": proto, "model": nm}
    for f in FILTERS:
        est, lo, hi = ST.bootstrap_ci(d[f])
        r.update({f: f"{est:.4f}", f + "_lo": f"{lo:.4f}", f + "_hi": f"{hi:.4f}"})
        r["n_" + f] = int(sum(np.isfinite(a).sum() for a in d[f]))
    for k in CLASSES:
        h = hits[(proto, nm, k)]
        hh, nn = sum(x[0] for x in h), sum(x[1] for x in h)
        r[f"hit20_{k}"] = f"{hh / nn:.4f}" if nn else ""
        r[f"n_{k}"] = nn
    rows.append(r)
with open(T / "E13_ontology.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

out = []
for proto in ("P1", "P2", "P3"):
    for f in FILTERS:
        res = []
        for a_, b_ in PAIRS:
            A, B = (proto, name(*a_)), (proto, name(*b_))
            if A not in per or B not in per:
                continue
            res.append((A[1], B[1], *ST.paired_bootstrap(per[A][f], per[B][f]),
                        sum(np.nanmean(x) > np.nanmean(y) for x, y in zip(per[A][f], per[B][f]))))
        adj = ST.holm([r[5] for r in res])
        for r, p in zip(res, adj):
            out.append({"protocol": proto, "metric": f, "a": r[0], "b": r[1], "diff": f"{r[2]:+.4f}",
                        "lo": f"{r[3]:+.4f}", "hi": f"{r[4]:+.4f}", "p": f"{r[5]:.3f}", "holm_p": f"{p:.3f}",
                        "seeds_a_gt_b": f"{r[6]}/{len(SEEDS)}"})
with open(T / "E13_ontology_pairs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
with open(T / "E13_composition.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(comp[0]))
    w.writeheader()
    w.writerows(comp)

# class composition of the E10 cases (KR-EASE overall top 20, EASE not), P1 and P2
case_rows = []
for proto in ("P1", "P2"):
    cc = {"a_only": {k: 0 for k in CLASSES}, "b_only": {k: 0 for k in CLASSES}}
    for seed in SEEDS:
        s = C.split(proto, seed)
        rare = s.Xfit.sum(0) < 20
        za = np.load(C.RUNS / proto / f"seed{seed}" / "krease_th__overall.npz")["top50_excl"][:, :20]
        zb = np.load(C.RUNS / proto / f"seed{seed}" / "ease__overall.npz")["top50_excl"][:, :20]
        for i in range(len(s.test.rows)):
            obs = np.flatnonzero(s.test.obs[i] > 0)
            for j in np.flatnonzero((s.test.hid[i] > 0) & rare):
                ia, ib = j in za[i], j in zb[i]
                if ia != ib:
                    cc["a_only" if ia else "b_only"][classify(obs, j)] += 1
    for k, v in cc.items():
        case_rows.append({"protocol": proto, "direction": k, **v, "total": sum(v.values())})
with open(T / "E13_cases.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(case_rows[0]))
    w.writeheader()
    w.writerows(case_rows)
print(json.dumps(case_rows))
for c in comp:
    print(c)
