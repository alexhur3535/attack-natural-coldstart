"""Dev-seed factsheet before the v2 freeze (seeds 0-2, numbers only, no paper sentences).
usage. bin/py src/v2/factsheet_dev2.py  -> results/v2/factsheets/dev_20261129.md
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.v2 import dev as DV  # noqa: E402

D = ROOT / "results/v2/dev"
OUT = ROOT / "results/v2/factsheets/dev_20261129.md"
SEEDS = (0, 1, 2)


def vals(proto, model, crit, key):
    x = []
    for s in SEEDS:
        f = D / proto / f"seed{s}" / f"{model}.json"
        if f.exists():
            v = json.loads(f.read_text())["test"].get(crit, {}).get(key)
            if v is not None and v == v:
                x.append(v)
    return x


def table(proto, crits, models, keys, title):
    head = [f"{c} {k}" for c in crits for k in keys]
    lines = [f"### {title}", "", "| 모델 | " + " | ".join(head) + " | 시드 |", "|---" * (len(head) + 2) + "|"]
    for m in models:
        cells, n = [], 0
        for c in crits:
            for k in keys:
                x = vals(proto, m, c, k)
                n = max(n, len(x))
                cells.append(f"{np.mean(x):.3f}" if x else "")
        if n:
            lines.append(f"| {m} | " + " | ".join(cells) + f" | {n} |")
    return "\n".join(lines) + "\n"


def route_w():
    lines = ["### route 가중치 w 선택 (P1 개발, 시드별)", "", "| 시드 | overall | tail |", "|---|---|---|"]
    for s in SEEDS:
        sel = json.loads((D / "P1" / f"seed{s}" / "route.json").read_text())["selected"]
        lines.append(f"| {s} | {sel['overall']['w']} | {sel['tail']['w']} |")
    return "\n".join(lines) + "\n"


def cold_counts():
    lines = ["### cold 기법 수와 무작위 순위 기대값 (시드 0)", "",
             "| 프로토콜 | cold 기법 수 | 시험 fold cold 정답 보고서 | 무작위 coldonly R@10 근사 (10/cold 수) |",
             "|---|---|---|---|"]
    for p in ("P4", "P6", "P5"):
        sp = DV.split(p, 0)
        nc = int(np.asarray(sp.test.target_mask).sum())
        nr = int((sp.test.hid[:, sp.test.target_mask].sum(1) > 0).sum())
        lines.append(f"| {p} | {nc} | {nr} | {min(1.0, 10 / nc):.3f} |")
    return "\n".join(lines) + "\n"


WARM = ["pop", "iknn", "rp3b", "rp3b_kth", "rp3b_kall", "ease", "ease_pop", "edlae", "ease_dan", "krease_th",
        "l3ae_tfidf", "l3ae_bge", "marec", "kplae_nnls", "kplae_uni", "multvae", "route", "hier_rule", "content_th",
        "content_nnls"]
COLD = ["rp3b", "rp3b_kall", "krease_th", "l3ae_bge", "kplae_uni", "kplae_uni_m", "marec", "multvae", "route",
        "krease_th+cal", "kplae_uni+cal", "rp3b_kall+cal", "krease_th+prop", "kplae_uni+prop", "rp3b_kall+prop",
        "hier_rule", "content_th"]
KW = ["R@20", "tailR@20<20", "Cov@20"]
KC = ["R@20", "cold_R@20", "coldonly_R@10"]

s = ["# v2 개발 시드 factsheet (시드 0~2, 2026-11-29, 설계 고정 직전)", "",
     "- 숫자는 `results/v2/dev/`에서 `src/v2/factsheet_dev2.py`로 뽑았다. 시험 시드 20~24는 아직 쓰지 않았다",
     "- 값은 각 시드의 검증 선택 설정을 그 시드의 개발 시험 fold에 적용한 결과의 시드 평균",
     "- 동점 처리 수정(PLAN_v2.md 11.1) 뒤 전체 재실행 결과. 재현율과 NDCG는 동점 묶음 안 무작위 순서의 기댓값 (ties expected)",
     "- 그래서 cold 점수가 모두 같은 모델의 coldonly R@10은 무작위 기대값과 같다",
     "- P2는 Mult-VAE와 route가 시드 0만 있다 (CPU 시간, 고정에 필요 없음)",
     "- P5 cold는 P4 cold 선택(사전 지정 주 결과), cold_p6는 P6 cold 선택(비교). P5 검증에는 새 기법이 없다", ""]
s.append(cold_counts())
s.append(table("P1", ["overall", "tail"], WARM, KW, "P1 보고서 분할"))
s.append(table("P2", ["overall", "tail"], WARM, KW, "P2 URL 묶음 분할"))
s.append(route_w())
s.append(table("P4", ["cold"], COLD, KC, "P4 무작위 층화 10% cold, cold 기준"))
s.append(table("P6", ["cold"], COLD, KC, "P6 빈도 맞춤 무작위 cold, cold 기준"))
s.append(table("P5", ["cold", "cold_p6"], COLD, KC, "P5 2022년 이후 새 기법 cold"))
s.append(table("P5", ["overall"], COLD, KC, "P5 overall 기준 (cold 신호 없이 고른 경우)"))
kd4 = ROOT / "results/v2/kd/kd4_seeds0_1_2.csv"
if kd4.exists():
    rows = list(csv.DictReader(open(kd4)))
    keys = list(rows[0])
    s += ["### KD4 cold 집합 진단 (시드 0~2)", "", "| " + " | ".join(keys) + " |", "|---" * len(keys) + "|"]
    s += ["| " + " | ".join(r[k] for k in keys) + " |" for r in rows] + [""]
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(s))
print(OUT)
