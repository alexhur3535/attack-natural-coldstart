#!/usr/bin/env bash
# Regenerate results/factsheets/E1_P0.md from results/tables/E1_P0_*.csv and configs/selected/P0.
# usage. bash src/eval/factsheet_e1.sh   (run aggregate.py first)
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=bin/py
MODELS="ease ease_pop tie_wals wmf bpr multvae lightgcn"
F=results/factsheets/E1_P0.md
{
cat <<'EOF'
# E1 P0 프로토콜 TIE 재현과 EASE 비교 (2026-11-18)

- 분할 TIE `build_train_test_validation` 이식 (상호작용 단위, 테스트 20%, 학습의 10% 검증), 시드 5~9
- 학습은 학습 상호작용만 사용, 점수는 학습 행 그대로 (보고서가 학습 행렬에 있음)
- 선택 검증 R@20 최대 (TIE 방식 평가), 격자는 `src/models/registry.py`, 선택 설정은 `configs/selected/P0/`, 잠금은 `data/locked/`
- 평가 방식 tie는 관측 기법을 순위에서 빼지 않고 동점은 비관적 처리 (TIE 코드와 같음), excl은 관측 기법을 뺌
- 신뢰구간은 시드별 테스트 보고서 재표집 bootstrap 1,000회, 차이는 같은 표집의 paired bootstrap, Holm 보정은 표 안 비교 전체
- 희소는 학습 빈도 20 미만 기법, Cov@20은 상위 20에 한 번이라도 나온 기법 비율, AvgPop@20은 추천 기법의 평균 학습 빈도
- 생성 스크립트 `src/eval/factsheet_e1.sh`

## TIE 논문 보고값과 대조 (TIE 방식 평가 R@20)

| 모델 | TIE 논문 | 이 재현 (시드 5~9 평균) |
|---|---|---|
EOF
$PY - <<'EOF'
import csv
r = {x["model"]: x for x in csv.DictReader(open("results/tables/E1_P0_tie.csv"))}
for m, paper, lab in (("pop", "0.3419", "빈도"), ("tie_wals", "0.4037 (WMF)", "TIE WALS 이식"),
                      ("wmf", "0.4037 (WMF)", "교과서식 WMF"), ("bpr", "0.4001", "BPR (GPU 미니배치)")):
    print(f"| {lab} | {paper} | {float(r[m]['R@20']):.3f} [{float(r[m]['R@20_lo']):.3f}, {float(r[m]['R@20_hi']):.3f}] |")
EOF
echo
echo "## 표 1. TIE 방식 평가 (기준 모델 tie_wals)"; echo
$PY src/eval/factsheet_table.py results/tables/E1_P0_tie.csv
echo "## 표 2. 관측 제외 평가 (기준 모델 tie_wals)"; echo
$PY src/eval/factsheet_table.py results/tables/E1_P0_excl.csv
echo "## 표 3. EASE 대비 차이 (기준 모델 ease, Holm 보정은 평가 방식별 표 안에서)"; echo
echo "| 모델 | 평가 | R@20 차이 [95% CI] | Holm p | 희소 차이 [95% CI] | Holm p |"
echo "|---|---|---|---|---|---|"
$PY - <<'EOF'
import csv
p = lambda x: "<0.001" if float(x) < 0.001 else f"{float(x):.3f}"
for mode in ("tie", "excl"):
    for r in csv.DictReader(open(f"results/tables/E1_P0_{mode}_refease.csv")):
        if not r.get("d_R@20"):
            continue
        print(f"| {r['model']} | {mode} | {float(r['d_R@20']):+.3f} [{float(r['d_R@20_lo']):.3f}, {float(r['d_R@20_hi']):.3f}] | "
              f"{p(r['pholm_R@20'])} | {float(r['d_tailR@20<20']):+.3f} [{float(r['d_tailR@20<20_lo']):.3f}, "
              f"{float(r['d_tailR@20<20_hi']):.3f}] | {p(r['pholm_tailR@20<20'])} |")
EOF
echo
echo "## 표 4. 시드별 선택 설정 (전체 기준, 시드 5, 6, 7, 8, 9 순)"; echo
echo "| 모델 | 격자 | 선택 |"; echo "|---|---|---|"
MODELS="$MODELS" $PY - <<'EOF'
import json, os, sys
sys.path.insert(0, ".")
for m in os.environ["MODELS"].split():
    # grid as evaluated on P0 (from the selection file, not the current registry)
    g = [r["hp"] for r in json.load(open(f"configs/selected/P0/seed5/{m}.json"))["grid"]]
    axes = {k: sorted({h[k] for h in g}) for k in g[0]}
    sel = [json.load(open(f"configs/selected/P0/seed{s}/{m}.json"))["selected"]["overall"] for s in range(5, 10)]
    fmt = lambda d: " ".join(f"{k}={v:g}" for k, v in d.items())
    print(f"| {m} | {len(g)}개, " + ", ".join(f"{k} {{{', '.join(f'{v:g}' for v in vs)}}}" for k, vs in axes.items())
          + " | " + " / ".join(fmt(d) for d in sel) + " |")
EOF
cat <<'EOF'

## 사실 메모

- tie_wals는 TIE `WalsRecommender` 갱신식을 그대로 옮긴 것이다. TIE 코드에서 c는 계산에 쓰이지 않는다 (`tests/test_factor.py`에서 확인).
- wmf는 Hu, Koren, Volinsky (2008) 가중 MF이고 신뢰도는 1 + alpha·관측이다.
- bpr은 TIE의 목적함수와 표본 추출을 유지하고 배치 4096 미니배치로 돌렸다. TIE 원 코드는 기법 인덱스 611 상한이 하드코딩되어 현재 데이터(627개)에서 실패한다.
- multvae는 Liang 외 (2018) 구조 (은닉 600, 입력 dropout 0.5, KL 가중치 선형 증가, Adam 1e-3, 배치 500), TF로 직접 구현 (`src/models/neural.py`).
- lightgcn은 He 외 (2020) 구조 (차원 64, 층 평균, BPR 손실, Adam 1e-3, 배치 2048), TF로 직접 구현. P0에서는 학습된 보고서 임베딩을 그대로 쓴다.
- 격자를 테스트 전에 넓힌 기록. wmf k, bpr lr과 epochs, multvae 전체 축 (v2), lightgcn 두 번 (v3). 이유는 모두 검증 격자 끝 선택이고 `results/audit_log.jsonl` note 항목에 있다. 이전 선택은 `configs/selected_superseded/P0/`.
- tie_wals 격자는 TIE 격자와 같다 (k 하한 4).
- 시드당 테스트 보고서 평균 3,302개.

## 남은 격자 끝 선택 (전체 기준)

EOF
$PY src/eval/edge_report.py P0 $MODELS
} > "$F"
grep -n -E ":|;" "$F" && { echo "forbidden punctuation in $F"; exit 1; } || true
echo "wrote $F"
