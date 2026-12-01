"""Split sizes per protocol and seed (no model involved). Used to document the P1 ratio
decision. Counts test reports kept (>= 2 techniques, half observed), reports with at least
one rare target (training frequency < 20), and rare target items.

usage. bin/py src/eval/split_stats.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C, protocols as P  # noqa: E402

ds = C.data()
print("| 비율 | 프로토콜 | 시드 | 학습 보고서 | 검증 보고서 (평가) | 테스트 보고서 (평가) | 희소 정답 보유 테스트 보고서 | 테스트 희소 정답 수 |")
print("|---|---|---|---|---|---|---|---|")
for ratios in ((0.8, 0.1, 0.1), P.RATIOS):
    for proto in ("P1", "P2"):
        acc = []
        for seed in C.TEST_SEEDS:
            s = P.p1(ds.X, seed, ratios) if proto == "P1" else P.p2(ds.X, ds.comp, seed, ratios)
            freq = s.Xfit.sum(0)
            tail = freq < 20
            th = s.test.hid[:, tail].sum(1)
            acc.append((len(s.meta["train_rows"]), len(s.val.rows), len(s.test.rows), int((th > 0).sum()), int(th.sum())))
            print(f"| {'/'.join(f'{int(round(r*100))}' for r in ratios)} | {proto} | {seed} | " + " | ".join(str(x) for x in acc[-1]) + " |")
        m = np.mean(acc, 0)
        print(f"| {'/'.join(f'{int(round(r*100))}' for r in ratios)} | {proto} | 평균 | " + " | ".join(f"{x:.0f}" for x in m) + " |")
