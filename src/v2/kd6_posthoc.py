"""KD6 (post hoc, 2026-11-30, after the v2 test runs). Relation-wise neighbourhood of the cold sets.

Why. KD5 on the test seeds showed that the relation carrying cold-only transfer flips between the frequency-matched
random cold set (P6, description text first) and the natural cold set (P5, mitigations first, text near zero).
KD4 measured the share of a cold technique's knowledge in-weight that comes from other cold techniques only for
the uniform and the text + hierarchy mixes. KD6 splits it by relation and adds whether the warm in-weight lands on
techniques that really co-occur with the cold technique. This was not planned before the test runs, so it is
logged as post hoc with its predictions before it runs.

For a cold technique j and a relation prior P_r (row top-50, row-normalised, as in the models), the score of j for
a report is sum_i obs_i B_ij and B_.j of a cold column follows P_r[:, j] (KP-LAE proposition), so the in-weight
column P_r[:, j] is what transfer can use.
  coverage       share of cold j with any in-weight
  from_cold      share of j's in-weight that comes from other cold techniques (mean over covered j). An observed
                 technique is almost never cold, so this part is unusable
  useful_share   share of j's in-weight on warm techniques that co-occur with j somewhere in the full data
                 (mean over covered j), the precision of one-hop transfer
  useful_cover   share of j's full-data co-occurrence mass that sits on warm techniques giving j in-weight
                 (mean over cold j that co-occur with anything), the recall of one-hop transfer
The full-data co-occurrence uses all reports (descriptive, like KD4 cooc_with_cold). No model is fitted.
Then the relation-level means are compared with the KD5 single-relation gain and Shapley value on the test seeds.

Second step (added 2026-11-30 after the first step, logged with its own predictions). The first step measures the
column mass of a cold technique, which matters for the mixed ranking. Cold-only R@10 ranks the cold techniques among
themselves for given observed (warm) techniques, so the matching quantity is row-wise.
  cold_auc       for a warm technique i, ROC AUC of P_r[i, cold] for "j co-occurs with i in the full data" among
                 the cold techniques (ties count one half, a row without in-weight on cold gives 0.5). Weighted
                 mean over warm i by the co-occurrence of i with cold techniques.

usage. bin/py src/v2/kd6_posthoc.py [--step2]  -> results/v2/kd/kd6_posthoc*.csv, kd6b_posthoc*.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval import common as C  # noqa: E402
from src.v2 import dev as D  # noqa: E402
from src.v2 import run_test_v2 as RT  # noqa: E402

OUT = ROOT / "results" / "v2" / "kd"
ATTR = ROOT / "results" / "v2" / "test_attrib"
SEEDS = (20, 21, 22, 23, 24)
PROTOS = ("P4", "P6", "P5")
PREDICTIONS = [
    "P5. txt and emb have a larger from_cold than mit, and a smaller useful_share or useful_cover than mit",
    "P6. txt has a useful_cover at least as large as mit",
    "Across (protocol in P6 P5) x relation, the KD5 single-relation cold-only gain rises with useful_cover "
    "(Spearman rho > 0)",
]


def stats(P, G, cold):
    cj = np.flatnonzero(cold)
    warm = ~cold
    out = dict(coverage=[], from_cold=[], useful_share=[], useful_cover=[])
    for j in cj:
        col = P[:, j].copy()
        col[j] = 0.0
        tot = col.sum()
        g = G[:, j].copy()
        g[j] = 0.0
        out["coverage"].append(float(tot > 0))
        if tot > 0:
            out["from_cold"].append(col[cold].sum() / tot)
            out["useful_share"].append(col[warm & (g > 0)].sum() / tot)
        if g.sum() > 0:
            out["useful_cover"].append(g[warm & (col > 0)].sum() / g.sum())
    return {k: float(np.mean(v)) if v else float("nan") for k, v in out.items()}


def kd5_means():
    """(protocol, relation) -> mean over seeds and the two KD5 models of the cold-criterion single gain and
    Shapley value on coldonly_R@10."""
    acc = {}
    for f in sorted(ATTR.glob("*_cold.json")):
        o = json.loads(f.read_text())
        for r in D.RELS:
            a = acc.setdefault((o["protocol"], r), {"single": [], "shapley": []})
            a["single"].append(o["single"]["coldonly_R@10"][r])
            a["shapley"].append(o["shapley"]["coldonly_R@10"][r])
    return {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in acc.items()}


def main():
    RT.append({"event": "analysis_v2", "name": "KD6 relation-wise cold neighbourhood", "post_hoc": True,
               "reason": "requested by the user on 2026-11-30 after seeing the KD5 test result (relation flip "
                         "between P6 and P5). descriptive, no model fit, no change to any frozen result",
               "predictions": PREDICTIONS, "status": "start"})
    ds = C.data()
    X = ds.X.astype(np.float64)
    G = X.T @ X
    rows = []
    for proto in PROTOS:
        for seed in SEEDS:
            cold = np.asarray(D.split(proto, seed).meta["cold"], dtype=bool)
            for r in D.RELS:
                s = stats(D.rel_mats()[r], G, cold)
                rows.append(dict(protocol=proto, seed=seed, relation=r, n_cold=int(cold.sum()),
                                 **{k: round(v, 4) for k, v in s.items()}))
    _write(OUT / "kd6_posthoc.csv", rows)

    k5 = kd5_means()
    joined = []
    for proto in PROTOS:
        for r in D.RELS:
            rs = [x for x in rows if x["protocol"] == proto and x["relation"] == r]
            m = {k: round(float(np.nanmean([x[k] for x in rs])), 4)
                 for k in ("coverage", "from_cold", "useful_share", "useful_cover")}
            kd5 = k5.get((proto, r), {})
            joined.append(dict(protocol=proto, relation=r, **m,
                               kd5_single=round(kd5["single"], 4) if kd5 else "",
                               kd5_shapley=round(kd5["shapley"], 4) if kd5 else ""))
    _write(OUT / "kd6_posthoc_vs_kd5.csv", joined)
    pts = [j for j in joined if j["kd5_single"] != ""]
    rho = {}
    for k in ("from_cold", "useful_share", "useful_cover"):
        for t in ("kd5_single", "kd5_shapley"):
            res = spearmanr([p[k] for p in pts], [p[t] for p in pts])
            rho[f"{k}~{t}"] = [round(float(res.statistic), 3), round(float(res.pvalue), 4)]
    json.dump({"n_points": len(pts), "spearman": rho}, open(OUT / "kd6_posthoc_spearman.json", "w"), indent=1)
    RT.append({"event": "analysis_v2", "name": "KD6 relation-wise cold neighbourhood", "post_hoc": True,
               "status": "done", "outputs": ["results/v2/kd/kd6_posthoc.csv", "results/v2/kd/kd6_posthoc_vs_kd5.csv",
                                             "results/v2/kd/kd6_posthoc_spearman.json"]})
    for j in joined:
        print(j)
    print(json.dumps(rho))


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


PREDICTIONS_B = [
    "P5. mit has a higher cold_auc than txt",
    "P6. txt has a cold_auc at least as high as mit",
    "Across (protocol in P6 P5) x relation, the KD5 single-relation cold-only gain rises with cold_auc (rho > 0)",
]


def row_auc(P, G, cold):
    from scipy.stats import rankdata
    cj = np.flatnonzero(cold)
    wi = np.flatnonzero(~cold)
    Pc, Gc = P[np.ix_(wi, cj)], G[np.ix_(wi, cj)]
    aucs, wts = [], []
    for a, g in zip(Pc, Gc):
        pos = g > 0
        npos, nneg = int(pos.sum()), int((~pos).sum())
        if npos == 0 or nneg == 0:
            continue
        r = rankdata(a)     # average ranks, ties count one half
        aucs.append((r[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))
        wts.append(g.sum())
    return float(np.average(aucs, weights=wts))


def main_b():
    RT.append({"event": "analysis_v2", "name": "KD6b row-wise cold discrimination", "post_hoc": True,
               "reason": "second post hoc step after KD6 step 1 did not explain why mit leads on P5 (its useful "
                         "column mass is below txt). row-wise AUC matches the cold-only ranking. descriptive",
               "predictions": PREDICTIONS_B, "status": "start"})
    ds = C.data()
    X = ds.X.astype(np.float64)
    G = X.T @ X
    np.fill_diagonal(G, 0)
    rows = []
    for proto in PROTOS:
        for seed in SEEDS:
            cold = np.asarray(D.split(proto, seed).meta["cold"], dtype=bool)
            for r in D.RELS:
                rows.append(dict(protocol=proto, seed=seed, relation=r, cold_auc=round(row_auc(D.rel_mats()[r], G, cold), 4)))
    _write(OUT / "kd6b_posthoc.csv", rows)
    k5 = kd5_means()
    joined = []
    for proto in PROTOS:
        for r in D.RELS:
            v = float(np.mean([x["cold_auc"] for x in rows if x["protocol"] == proto and x["relation"] == r]))
            kd5 = k5.get((proto, r), {})
            joined.append(dict(protocol=proto, relation=r, cold_auc=round(v, 4),
                               kd5_single=round(kd5["single"], 4) if kd5 else "",
                               kd5_shapley=round(kd5["shapley"], 4) if kd5 else ""))
    _write(OUT / "kd6b_posthoc_vs_kd5.csv", joined)
    pts = [j for j in joined if j["kd5_single"] != ""]
    rho = {}
    for t_ in ("kd5_single", "kd5_shapley"):
        res = spearmanr([p["cold_auc"] for p in pts], [p[t_] for p in pts])
        rho[f"cold_auc~{t_}"] = [round(float(res.statistic), 3), round(float(res.pvalue), 4)]
    for proto in ("P6", "P5"):
        q = [p for p in pts if p["protocol"] == proto]
        res = spearmanr([p["cold_auc"] for p in q], [p["kd5_single"] for p in q])
        rho[f"within_{proto}_cold_auc~kd5_single"] = [round(float(res.statistic), 3), round(float(res.pvalue), 4)]
    json.dump({"n_points": len(pts), "spearman": rho}, open(OUT / "kd6b_posthoc_spearman.json", "w"), indent=1)
    RT.append({"event": "analysis_v2", "name": "KD6b row-wise cold discrimination", "post_hoc": True,
               "status": "done", "outputs": ["results/v2/kd/kd6b_posthoc.csv", "results/v2/kd/kd6b_posthoc_vs_kd5.csv",
                                             "results/v2/kd/kd6b_posthoc_spearman.json"]})
    for j in joined:
        print(j)
    print(json.dumps(rho))


PREDICTIONS_C = [
    "If mit coverage acts as a popularity proxy on P5, cold techniques with mit in-weight have a higher full-data "
    "frequency and a larger share of the cold test targets than their item share",
]


def main_c():
    """Step 3. Does having any in-weight in a relation (coverage) mark the frequent cold techniques? A relation that
    gives in-weight only to the frequent part of the cold set ranks those above the rest (zero, tied at the bottom)
    and gains cold-only recall without any pairwise knowledge."""
    RT.append({"event": "analysis_v2", "name": "KD6c coverage as popularity proxy", "post_hoc": True,
               "reason": "third post hoc step after KD6 steps 1 and 2 did not explain why mit leads on P5. checks a "
                         "possible artifact (coverage correlated with frequency). descriptive. rerun once on "
                         "2026-11-30 to add the coverage-only ranker (proxy_coldonly_R10), same predictions",
               "predictions": PREDICTIONS_C, "status": "start"})
    ds = C.data()
    X = ds.X.astype(np.float64)
    freq = X.sum(0)
    rows = []
    for proto in PROTOS:
        for seed in SEEDS:
            s = D.split(proto, seed)
            cold = np.asarray(s.meta["cold"], dtype=bool)
            cj = np.flatnonzero(cold)
            tgt = np.asarray(s.test.hid[:, cold].sum(0)).ravel()
            for r in D.RELS:
                P = D.rel_mats()[r].copy()
                np.fill_diagonal(P, 0)
                cov = P[:, cj].sum(0) > 0
                # coverage-only ranker. every report gets the same scores, 1 for covered cold techniques, 0 else
                # (warm columns 0). cold-only R@10 with expected ties is what coverage alone buys
                S = np.zeros((s.test.obs.shape[0], X.shape[1]))
                S[:, cj[cov]] = 1.0
                proxy = D.ev(S, s.test, s.Xfit.sum(0)).get("coldonly_R@10", float("nan"))
                rows.append(dict(protocol=proto, seed=seed, relation=r, proxy_coldonly_R10=round(float(proxy), 4),
                                 item_share_covered=round(float(cov.mean()), 4),
                                 target_share_covered=round(float(tgt[cov].sum() / max(tgt.sum(), 1)), 4),
                                 freq_covered=round(float(freq[cj][cov].mean()) if cov.any() else float("nan"), 1),
                                 freq_uncovered=round(float(freq[cj][~cov].mean()) if (~cov).any() else float("nan"), 1)))
    _write(OUT / "kd6c_posthoc.csv", rows)
    summ = []
    for proto in PROTOS:
        for r in D.RELS:
            q = [x for x in rows if x["protocol"] == proto and x["relation"] == r]
            summ.append(dict(protocol=proto, relation=r, **{k: round(float(np.nanmean([x[k] for x in q])), 4)
                                                             for k in ("proxy_coldonly_R10", "item_share_covered", "target_share_covered",
                                                                       "freq_covered", "freq_uncovered")}))
    _write(OUT / "kd6c_posthoc_summary.csv", summ)
    RT.append({"event": "analysis_v2", "name": "KD6c coverage as popularity proxy", "post_hoc": True,
               "status": "done", "outputs": ["results/v2/kd/kd6c_posthoc.csv", "results/v2/kd/kd6c_posthoc_summary.csv"]})
    for x in summ:
        print(x)


if __name__ == "__main__":
    main_c() if "--step3" in sys.argv else main_b() if "--step2" in sys.argv else main()
