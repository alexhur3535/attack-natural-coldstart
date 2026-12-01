"""Markdown table of grid-edge selections (overall criterion) and the validation R@20 gap
to the neighbouring grid value on that axis, from configs/selected/<P>/seed*/<model>.json.

usage. bin/py src/eval/edge_report.py P0 ease ease_pop tie_wals wmf bpr multvae lightgcn
       bin/py src/eval/edge_report.py P1 wmf bpr --seeds 10 11 12 13 14   (default seeds C.TEST_SEEDS)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402

args = sys.argv[1:]
seeds = C.TEST_SEEDS
if "--seeds" in args:
    i = args.index("--seeds")
    seeds, args = tuple(int(x) for x in args[i + 1:]), args[:i]
proto, models = args[0], args[1:]
print("| 모델 | 축 | 시드 (선택 값) | 이웃 격자값 대비 검증 R@20 차이 최대 |")
print("|---|---|---|---|")
for m in models:
    files = {s: C.SELECTED / proto / f"seed{s}" / f"{m}.json" for s in seeds}
    d0 = json.loads(files[seeds[0]].read_text())
    grid = [r["hp"] for r in d0["grid"]]
    for axis in grid[0]:
        vals = sorted({h[axis] for h in grid})
        if len(vals) < 2:
            continue
        hits = []
        for s, f in files.items():
            d = json.loads(f.read_text())
            sel = d["selected"]["overall"]
            if sel[axis] not in (vals[0], vals[-1]):
                continue
            nb = vals[1] if sel[axis] == vals[0] else vals[-2]
            g = {json.dumps(r["hp"], sort_keys=True): r["val"]["R@20"] for r in d["grid"]}
            gap = g[json.dumps(sel, sort_keys=True)] - g[json.dumps({**sel, axis: nb}, sort_keys=True)]
            hits.append((s, sel[axis], gap))
        if hits:
            print(f"| {m} | {axis} | " + ", ".join(f"{s} ({v:g})" for s, v, _ in hits)
                  + f" | {max(x for *_, x in hits):.3f} |")
