"""Average v2 dev results over seeds. usage. bin/py src/v2/summarize.py P1 [--crit overall tail]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("protocol")
ap.add_argument("--crit", nargs="+", default=["overall", "tail", "cold"])
ap.add_argument("--root", default=str(ROOT / "results/v2/dev"))
a = ap.parse_args()
base = Path(a.root) / a.protocol
res = {}
for f in sorted(base.glob("seed*/*.json")):
    o = json.loads(f.read_text())
    for c, v in o["test"].items():
        res.setdefault((o["model"], c), []).append(v)
keys = ["R@20", "NDCG@20", "tailR@20<20", "tailR@20<5", "Cov@20", "cold_R@20", "coldonly_R@10"]
print(f"{'model':14s} {'crit':7s} n " + " ".join(f"{k:>11s}" for k in keys))
order = sorted(res, key=lambda k: (k[1], -np.mean([v["R@20"] for v in res[k]])))
for m, c in order:
    if c not in a.crit:
        continue
    vs = res[(m, c)]
    cells = []
    for k in keys:
        x = [v[k] for v in vs if k in v and np.isfinite(v[k])]
        cells.append(f"{np.mean(x):11.3f}" if x else f"{'':11s}")
    print(f"{m:14s} {c:7s} {len(vs)} " + " ".join(cells))
