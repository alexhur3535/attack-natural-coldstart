"""Factsheet for E12 (P3 failure analysis). Reads results/tables/E12_*.csv and E8_P3_sweep.csv.
usage. bin/py src/eval/factsheet_e12.py"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402

T = C.ROOT / "results" / "tables"
rd = lambda n: list(csv.DictReader(open(T / n)))
sig, pairs, reach, sweep = rd("E12_P3_signal.csv"), rd("E12_P3_signal_pairs.csv"), rd("E12_reach.csv"), rd("E8_P3_sweep.csv")
NAME = {"knowledge_only_th": "지식만 (P_th)", "knowledge_only_dir": "지식만 (방향성 P_dir, 사후)",
        "krease_th@overall": "KR-EASE 전체 기준", "krease_th@tail": "KR-EASE 희소 기준",
        "ease@overall": "EASE", "bpr@overall": "BPR", "lightgcn@overall": "LightGCN"}
ci = lambda r, k: f"{float(r[k]):.3f} [{float(r[k + '_lo']):.3f}, {float(r[k + '_hi']):.3f}]"

L = ["# E12 P3 실패 분석 (사후 분석, 시드 5~9 테스트)", "",
     "- 2026-11-21 사전 등록 후 실행 (audit note 두 건과 event analysis). 튜닝과 선택 없음",
     "- 잠긴 모델의 run 파일과, 학습이 필요 없는 지식만 점수 obs @ P를 같은 P3 테스트 보고서에서 비교",
     "- P_th는 KR-EASE와 같은 사전 정보 (설명 TF-IDF와 계층, 행별 상위 50). P_dir은 P_th에서 전술 순서가 같거나 뒤로 가는 연결을 0으로 두고 행 질량을 유지한 것. 개발 시드에서 방법으로 시험했다가 접은 형태라 이 행은 사후 분석",
     "- 희소는 학습과 검증 보고서 합친 빈도 20 미만. 신뢰구간과 차이는 시드별 테스트 보고서 재표집 bootstrap 1,000회, Holm 보정은 지표별 5개 비교 안에서",
     "- 원본 `results/tables/E12_P3_signal.csv`, `E12_P3_signal_pairs.csv`, `E12_reach.csv`, `E8_P3_sweep.csv`",
     "- 생성 스크립트 `src/eval/e12_p3_signal.py`, `src/eval/e8_sweep.py --protocol P3`, `src/eval/factsheet_e12.py`", "",
     "## 표 1. P3 테스트 R@20과 희소 R@20 [95% CI]", "",
     "| 모델 | R@20 | 희소 R@20 | 빈도 5 미만 R@20 | 시드별 희소 R@20 (5~9) |", "|---|---|---|---|---|"]
for r in sig:
    L.append(f"| {NAME[r['model']]} | {ci(r, 'R@20')} | {ci(r, 'tailR@20<20')} | {ci(r, 'tailR@20<5')} | "
             f"{', '.join(f'{float(x):.3f}' for x in r['per_seed_tailR@20<20'].split())} |")
L += ["", "## 표 2. 쌍 비교 (a에서 b를 뺀 값)", "",
      "| a | b | 지표 | 차이 [95% CI] | Holm p | a가 높은 시드 |", "|---|---|---|---|---|---|"]
MET = {"R@20": "R@20", "tailR@20<20": "희소 R@20"}
for r in pairs:
    L.append(f"| {NAME[r['a']]} | {NAME[r['b']]} | {MET[r['metric']]} | {r['diff']} [{r['lo']}, {r['hi']}] | "
             f"{r['holm_p']} | {r['seeds_a_gt_b']} |")
L += ["", "## 표 3. 도달 가능성 (점수 없음, 연결 수만)", "",
      "숨긴 희소 정답 가운데, 같은 보고서의 관측 기법에서 P_th 연결(상위 50 이웃)이 하나라도 닿는 비율", "",
      "| 프로토콜 | 시드 5 | 시드 6 | 시드 7 | 시드 8 | 시드 9 | 합산 |", "|---|---|---|---|---|---|---|"]
for p in ("P3", "P1"):
    rr = [r for r in reach if r["protocol"] == p]
    h, n = sum(int(r["reachable"]) for r in rr), sum(int(r["rare_targets"]) for r in rr)
    L.append(f"| {p} | " + " | ".join(f"{float(r['share']):.3f} ({r['reachable']}/{r['rare_targets']})" for r in rr)
             + f" | {h / n:.3f} ({h}/{n}) |")
L += ["", "## 표 4. KR-EASE의 mu, gamma 민감도 (P3 테스트, 잠긴 lam, 시드 평균)", "",
      "- 잠긴 krease_th 전체 기준 lam (시드 5~9 모두 1000). mu 0은 같은 lam의 EASE. mu 1000, 2000과 gamma 0.3, 0.5는 격자 밖 값",
      "- 칸은 R@20 / 희소 R@20", "", "| mu \\ gamma | 0 | 0.1 | 0.2 | 0.5 |", "|---|---|---|---|---|"]
for mu in sorted({float(r["mu"]) for r in sweep}):
    cells = []
    for g in (0.0, 0.1, 0.2, 0.5):
        r = next(x for x in sweep if float(x["mu"]) == mu and float(x["gamma"]) == g)
        cells.append(f"{float(r['R@20']):.3f} / {float(r['tailR@20<20']):.3f}")
    L.append(f"| {mu:g} | " + " | ".join(cells) + " |")
(C.ROOT / "results" / "factsheets" / "E12_P3_signal.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
