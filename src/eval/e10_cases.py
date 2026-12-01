"""E10. Case analysis from saved test top-50 lists (no new scoring of test folds).

Case = (seed, test report, hidden rare target t with training frequency < 20) such that t is in the
top 20 of model A (KR-EASE) and not in the top 20 of model B (EASE). Counts of such cases in both
directions are reported. Examples are drawn by a fixed rule stated before looking at any case.
shuffle all A-only cases with numpy default_rng(2026) and take the first n whose report and target
technique differ from the ones already taken.

usage. bin/py src/eval/e10_cases.py --protocol P1 --a krease_th --b ease --n 3 --out results/tables/E10_P1_cases
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", default="P1")
ap.add_argument("--a", default="krease_th")
ap.add_argument("--b", default="ease")
ap.add_argument("--prior", default="th")
ap.add_argument("--criterion", default="overall")
ap.add_argument("--seeds", type=int, nargs="+", default=list(C.TEST_SEEDS))
ap.add_argument("--k", type=int, default=20)
ap.add_argument("--thr", type=int, default=20)
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--out", required=True)
a = ap.parse_args()

ds, att = C.data(), C.attack()
name = lambda t: att.tech[t]["name"] if t in att.tech else "?"   # noqa: E731


def rank_of(top, j):
    w = np.flatnonzero(top == j)
    return int(w[0]) + 1 if len(w) else None


cases, rev, n_rare_targets = [], 0, 0
ctx = {}
for seed in a.seeds:
    s = C.split(a.protocol, seed)
    freq = s.Xfit.sum(0)
    za = np.load(C.RUNS / a.protocol / f"seed{seed}" / f"{a.a}__{a.criterion}.npz")
    zb = np.load(C.RUNS / a.protocol / f"seed{seed}" / f"{a.b}__{a.criterion}.npz")
    assert np.array_equal(za["fold_rows"], s.test.rows) and np.array_equal(zb["fold_rows"], s.test.rows)
    ctx[seed] = (s, freq)
    for i, row in enumerate(s.test.rows):
        hid = np.flatnonzero(s.test.hid[i] > 0)
        ta, tb = za["top50_excl"][i].astype(int), zb["top50_excl"][i].astype(int)
        for j in hid:
            if freq[j] >= a.thr:
                continue
            n_rare_targets += 1
            ra, rb = rank_of(ta[:50], j), rank_of(tb[:50], j)
            ina, inb = ra is not None and ra <= a.k, rb is not None and rb <= a.k
            if ina and not inb:
                cases.append((seed, i, int(row), int(j), ra, rb))
            elif inb and not ina:
                rev += 1

rng = np.random.default_rng(2026)
order = rng.permutation(len(cases))
picked, seen_r, seen_t = [], set(), set()
for idx in order:
    seed, i, row, j, ra, rb = cases[idx]
    if row in seen_r or j in seen_t:
        continue
    picked.append(cases[idx])
    seen_r.add(row)
    seen_t.add(j)
    if len(picked) == a.n:
        break

P = C.priors(None, [a.prior])[a.prior]
out_rows = []
for seed, i, row, j, ra, rb in picked:
    s, freq = ctx[seed]
    obs = np.flatnonzero(s.test.obs[i] > 0)
    hid = np.flatnonzero(s.test.hid[i] > 0)
    contrib = sorted(((P[o, j], o) for o in obs), reverse=True)[:3]
    rep = ds.reports[row]
    out_rows.append({
        "seed": seed, "report_id": rep["id"], "origin": rep.get("origin_of_data", ""),
        "groups": "/".join(rep.get("associated_groups", [])[:3]),
        "n_observed": len(obs), "n_hidden": len(hid),
        "target": f"{ds.techs[j]} {name(ds.techs[j])}", "target_train_freq": int(freq[j]),
        f"rank_{a.a}": ra, f"rank_{a.b}": rb if rb is not None else ">50",
        "top_prior_links": " / ".join(f"{ds.techs[o]} {name(ds.techs[o])} ({w:.3f})" for w, o in contrib if w > 0),
        "observed": " / ".join(f"{ds.techs[o]} {name(ds.techs[o])}" for o in obs),
    })

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
with open(str(out) + ".csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
    w.writeheader()
    w.writerows(out_rows)
# share of a-only cases where the target shares its base technique ID with an observed technique
base = lambda t: t.split(".")[0]   # noqa: E731
n_hier, n_obs = 0, []
for seed, i, row, j, ra, rb in cases:
    s, _ = ctx[seed]
    obs = np.flatnonzero(s.test.obs[i] > 0)
    n_obs.append(len(obs))
    n_hier += any(base(ds.techs[o]) == base(ds.techs[j]) for o in obs)
summary = {"a_only_same_base_technique": n_hier, "a_only_median_observed": float(np.median(n_obs)) if n_obs else None,
           "test_mean_observed": float(np.mean([float((ctx[sd][0].test.obs > 0).sum(1).mean()) for sd in a.seeds])),
           "test_median_observed": float(np.median(np.concatenate([(ctx[sd][0].test.obs > 0).sum(1) for sd in a.seeds]))),
           "protocol": a.protocol, "seeds": a.seeds, "a": a.a, "b": a.b, "criterion": a.criterion, "k": a.k,
           "rare_threshold": a.thr, "rare_targets_total": n_rare_targets, "a_only_hits": len(cases),
           "b_only_hits": rev, "rule": "default_rng(2026) permutation of a-only cases, distinct report and target"}
Path(str(out) + "_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary))
for r in out_rows:
    print(r)
