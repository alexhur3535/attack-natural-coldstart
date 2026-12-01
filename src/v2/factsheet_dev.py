"""Dev-seed factsheet (seeds 0-2, numbers only). usage. bin/py src/v2/factsheet_dev.py"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results/v2/dev"
OUT = ROOT / "results/v2/factsheets/dev_20261128.md"


def agg(proto, crit):
    res = {}
    for f in sorted((D / proto).glob("seed*/*.json")):
        o = json.loads(f.read_text())
        if crit in o["test"]:
            res.setdefault(o["model"], []).append(o["test"][crit])
    return res


def table(proto, crit, models, keys, title):
    r = agg(proto, crit)
    lines = [f"### {title}", "", "| 모델 | " + " | ".join(keys) + " | 시드 |", "|---" * (len(keys) + 2) + "|"]
    for m in models:
        if m not in r:
            continue
        cells = []
        for k in keys:
            x = [v[k] for v in r[m] if k in v and v[k] == v[k]]
            cells.append(f"{np.mean(x):.3f} (sd {np.std(x):.3f})" if x else "")
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {len(r[m])} |")
    return "\n".join(lines) + "\n"


P1M = ["pop", "iknn", "rp3b", "rp3b_kth", "rp3b_kall", "ease", "ease_pop", "edlae", "ease_dan", "krease_th",
       "l3ae_tfidf", "l3ae_bge", "marec", "kplae_nnls", "kplae_uni", "multvae", "hier_rule", "content_th",
       "content_nnls"]
CM = ["rp3b", "rp3b_kth", "rp3b_kall", "krease_th", "l3ae_tfidf", "l3ae_bge", "kplae_nnls", "kplae_uni", "marec",
      "krease_th+cal", "kplae_uni+cal", "rp3b_kall+cal", "ease+prop", "rp3b+prop", "krease_th+prop",
      "kplae_nnls+prop", "kplae_uni+prop", "rp3b_kall+prop", "hier_rule", "content_th", "content_nnls"]
K1 = ["R@20", "NDCG@20", "tailR@20<20", "tailR@20<5", "Cov@20"]
K2 = ["R@20", "cold_R@20", "coldonly_R@10"]
s = ["# v2 개발 시드 factsheet (시드 0~2, 2026-11-28)", "",
     "- 숫자는 `results/v2/dev/` 파일에서 `src/v2/factsheet_dev.py`로 뽑았다. 시험 시드 20~24는 아직 쓰지 않았다",
     "- 값은 각 시드의 검증 선택 설정을 그 시드의 시험 fold에 적용한 결과의 평균 (괄호는 시드 표준편차)",
     "- 무작위 순위 기대값. P4 cold R@20 약 0.032, coldonly R@10 10/60 = 0.167. P5 coldonly R@10 10/79 = 0.127",
     "- +cal은 cold 열 배율, +prop은 v1 E5 확장(지식 이웃의 학습된 열 평균). 둘 다 P1 선택 설정 고정, 배율만 P4 검증, P5는 P4 값 재사용", ""]
s.append(table("P1", "overall", P1M, K1, "P1 전체 기준 선택"))
s.append(table("P1", "tail", P1M, K1, "P1 희소 기준 선택 (검증 R@20 손실 0.01 이내)"))
s.append(table("P4", "cold", CM, K2, "P4 무작위 10% 기법 제거, cold 기준 선택"))
s.append(table("P5", "cold", CM, K2, "P5 2022년 이후 새 기법 79개 제거, cold 기준 선택"))
for name, title in (("kd1", "KD1 지식 관계와 데이터 연관 (전체 보고서)"), ("kd3", "KD3 설명되지 않는 강한 연관의 성격")):
    rows = list(csv.DictReader(open(ROOT / f"results/v2/kd/{name}.csv")))
    keys = list(rows[0])
    s += [f"### {title}", "", "| " + " | ".join(keys) + " |", "|---" * len(keys) + "|"]
    s += ["| " + " | ".join(r[k] for k in keys) + " |" for r in rows] + [""]
OUT.write_text("\n".join(s))
print(OUT)
