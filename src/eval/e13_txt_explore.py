"""E13 exploratory add-on (registered as exploratory in the 2026-11-21 amendment, not pre-registered as a test).
krease_txt (overall) vs ease and vs multvae on F1 and F2 rare R@20 (E13 definitions), P1 and P2, paired bootstrap
1,000, Holm within protocol x metric (2 pairs). Recomputes F1, F2 from saved top-50 lists.
usage. bin/py src/eval/e13_txt_explore.py  -> results/tables/E13_txt_explore.csv"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.eval import stats as ST  # noqa: E402

ds = C.data()
base = np.array([t.split(".")[0] for t in ds.techs])
is_sub = np.array(["." in t for t in ds.techs])


def cls(obs, j):
    same = [o for o in obs if base[o] == base[j] and o != j]
    return "UNR" if not same else ("PC" if any(is_sub[j] != is_sub[o] for o in same) else "SIB")


out = []
for proto in ("P1", "P2"):
    per = {}
    for seed in C.TEST_SEEDS:
        s = C.split(proto, seed)
        rare = s.Xfit.sum(0) < 20
        for m in ("krease_txt", "ease", "multvae"):
            top = np.load(C.RUNS / proto / f"seed{seed}" / f"{m}__overall.npz")["top50_excl"].astype(int)[:, :20]
            v = {"F1": np.full(len(top), np.nan), "F2": np.full(len(top), np.nan)}
            for i in range(len(top)):
                obs = np.flatnonzero(s.test.obs[i] > 0)
                tg = {j: cls(obs, j) for j in np.flatnonzero((s.test.hid[i] > 0) & rare)}
                for f, drop in (("F1", {"PC"}), ("F2", {"PC", "SIB"})):
                    keep = [j for j, k in tg.items() if k not in drop]
                    if keep:
                        v[f][i] = np.isin(keep, top[i]).mean()
            for f in v:
                per.setdefault((m, f), []).append(v[f])
    for f in ("F1", "F2"):
        res = [(b, *ST.paired_bootstrap(per[("krease_txt", f)], per[(b, f)])) for b in ("ease", "multvae")]
        for r, p in zip(res, ST.holm([r[4] for r in res])):
            out.append({"protocol": proto, "metric": f, "a": "krease_txt", "b": r[0],
                        "a_value": f"{np.mean([np.nanmean(x) for x in per[('krease_txt', f)]]):.4f}",
                        "b_value": f"{np.mean([np.nanmean(x) for x in per[(r[0], f)]]):.4f}",
                        "diff": f"{r[1]:+.4f}", "lo": f"{r[2]:+.4f}", "hi": f"{r[3]:+.4f}", "holm_p": f"{p:.3f}",
                        "status": "exploratory"})
with open(C.ROOT / "results" / "tables" / "E13_txt_explore.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for r in out:
    print(r)
