"""Aggregation after the neural additions (freeze_v2b). Re-runs the main tables of aggregate_v2.py (they pick up every
model under results/v2/test, the bootstrap is seeded so the frozen rows do not move) and writes the post hoc
addition families of results/v2/freeze_v2b.json to families_v2b.csv. families.csv (F1-F3) is not touched.

usage. bin/py src/v2/aggregate_v2b.py  -> results/v2/tables/{main_<P>.csv, families_v2b.csv}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval import stats as ST  # noqa: E402
from src.v2 import aggregate_v2 as A  # noqa: E402


def families_v2b():
    spec = json.loads((ROOT / "results" / "v2" / "freeze_v2b.json").read_text())["families"]
    out = []
    for fam, f in spec.items():
        for key in f["metrics"]:
            block = []
            for proto in f["protocols"]:
                for ma, mb in f["pairs"]:
                    r = A.paired(proto, ma, f["criterion"], mb, f["criterion"], key)
                    if r:
                        block.append(dict(family=fam, protocol=proto, metric=key, a=ma, b=mb, diff=r[0], lo=r[1],
                                          hi=r[2], p=r[3]))
            if block:
                adj = ST.holm([b["p"] for b in block])
                for b, q in zip(block, adj):
                    for k in ("diff", "lo", "hi"):
                        b[k] = round(b[k], 4)
                    b["p"], b["p_holm"] = round(b["p"], 4), round(q, 4)
                out += block
    A._write(A.OUT / "families_v2b.csv", out)


if __name__ == "__main__":
    A.main_tables()
    families_v2b()
    print("written main_*.csv and families_v2b.csv")
