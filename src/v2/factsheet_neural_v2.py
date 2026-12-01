"""Factsheet of the post hoc neural additions (freeze_v2b, seeds 20-24). Numbers only, no paper sentences.
Reads results/v2/tables/main_<P>.csv and families_v2b.csv (aggregate_v2b.py) and results/v2/test.
usage. bin/py src/v2/factsheet_neural_v2.py  -> results/v2/factsheets/test_v2b_neural.md
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.v2.factsheet_test_v2 import table  # noqa: E402

T = ROOT / "results/v2/tables"
TEST = ROOT / "results/v2/test"
OUT = ROOT / "results/v2/factsheets/test_v2b_neural.md"
SEEDS = (20, 21, 22, 23, 24)
NEW = ["lightgcn", "flowcf", "multvae_pia", "alpharec"]
REF_W = ["rp3b", "rp3b_kall", "kplae_uni", "multvae", "route"]
REF_C = ["rp3b_kall", "kplae_uni", "krease_th", "multvae", "route", "content_nnls"]
KW = ["R@20", "NDCG@20", "tailR@20<20", "Cov@20"]
KC = ["R@20", "cold_R@20", "coldonly_R@10"]


def selections():
    lines = ["### 시드별 검증 선택 (overall 기준)", "", "| 프로토콜 | 모델 | " + " | ".join(map(str, SEEDS)) + " |",
             "|---" * (len(SEEDS) + 2) + "|"]
    for p in ("P1", "P2", "P4", "P6"):
        crit = "cold" if p in ("P4", "P6") else "overall"
        for m in NEW:
            cells = []
            for s in SEEDS:
                f = TEST / p / f"seed{s}" / f"{m}.json"
                h = json.loads(f.read_text())["selected"].get(crit) if f.exists() else None
                cells.append(" ".join(f"{k}={v}" for k, v in sorted(h.items())) if h else "")
            lines.append(f"| {p} {crit} | {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def fam():
    f = T / "families_v2b.csv"
    if not f.exists():
        return ""
    lines = ["### 사후 추가 비교 F4, F5 (freeze_v2b에 시험 전 등록, 시드 층화 짝 부트스트랩 1000회, 군과 지표 안 Holm)",
             "", "- diff는 a 빼기 b", "", "| 군 | 프로토콜 | 지표 | a | b | diff | 95% 구간 | p | Holm p |",
             "|---" * 9 + "|"]
    for r in csv.DictReader(open(f)):
        lines.append(f"| {r['family']} | {r['protocol']} | {r['metric']} | {r['a']} | {r['b']} | "
                     f"{float(r['diff']):+.4f} | [{float(r['lo']):+.4f}, {float(r['hi']):+.4f}] | {float(r['p']):.4f} | "
                     f"{float(r['p_holm']):.4f} |")
    return "\n".join(lines) + "\n"


def seconds():
    lines = ["### 실행 시간 (초, 시드 평균, 격자 탐색과 재학습 포함, RTX 3090 한 장에 여러 작업을 함께 올린 상태)", "",
             "| 모델 | P1 | P2 | P4 | P6 | P5 |", "|---|---|---|---|---|---|"]
    for m in NEW:
        cells = []
        for p in ("P1", "P2", "P4", "P6", "P5"):
            xs = [json.loads((TEST / p / f"seed{s}" / f"{m}.json").read_text())["seconds"] for s in SEEDS
                  if (TEST / p / f"seed{s}" / f"{m}.json").exists()]
            cells.append(f"{sum(xs) / len(xs):.0f}" if xs else "")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    s = ["# v2 신경망 기준선 사후 추가 factsheet (시드 20~24, freeze_v2b 뒤)", "",
         "- 닫힌 형태 모델의 시험 결과를 본 뒤 추가한 기준선이다. 격자와 비교 군은 개발 시드 0~2에서 정하고 freeze_v2b로 고정한 뒤 시험 시드를 돌렸다",
         "- 숫자는 `results/v2/tables/`(aggregate_v2b.py)에서 `src/v2/factsheet_neural_v2.py`로 뽑았다. 값은 시드 평균, 괄호는 시드 층화 보고서 부트스트랩 95% 구간",
         "- 기존 행(rp3b, rp3b_kall, kplae_uni, krease_th, multvae, route, content_nnls)은 고정된 v2 결과를 다시 집계한 값이고 바뀌지 않았다",
         "- 구현과 원 코드와의 차이는 `src/v2/neural_v2.py` 머리말에 있다", ""]
    s.append(table("P1", ["overall", "tail"], NEW + REF_W, KW, "P1 보고서 분할"))
    s.append(table("P2", ["overall", "tail"], NEW + REF_W, KW, "P2 URL 묶음 분할"))
    s.append(table("P4", ["cold"], NEW + REF_C, KC, "P4 무작위 층화 10% cold, cold 기준"))
    s.append(table("P6", ["cold"], NEW + REF_C, KC, "P6 빈도 맞춤 무작위 cold, cold 기준"))
    s.append(table("P5", ["cold", "cold_p6"], NEW + REF_C, KC, "P5 2022년 이후 새 기법 cold"))
    s.append(fam())
    s.append(selections())
    s.append(seconds())
    OUT.write_text("\n".join(s))
    print(OUT)
