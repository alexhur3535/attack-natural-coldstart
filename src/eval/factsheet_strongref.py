"""Factsheet E2b. KR-EASE against the strongest baseline, paired bootstrap (from aggregate.py csv)
and per-seed signs (from results/runs/<P>/seed<s>/<model>__<crit>.json). No new test run.
usage. bin/py src/eval/factsheet_strongref.py"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [5, 6, 7, 8, 9]
CASES = [("P1", "multvae", "E2_P1_refmultvae"), ("P2", "multvae", "E2_P2_refmultvae"), ("P3", "bpr", "E2_P3_refbpr")]
NAMES = {"multvae": "Mult-VAE", "bpr": "BPR", "lightgcn": "LightGCN", "iknn": "ItemKNN", "krease_th": "KR-EASE"}


def summ(P, s, m, c):
    return json.load(open(ROOT / f"results/runs/{P}/seed{s}/{m}__{c}.json"))["summary"]["excl"]


def f(x):
    return f"{float(x):+.3f}"


out = ["# E2b KR-EASE 대 가장 강한 기준선 (기존 테스트 출력 재집계, 새 테스트 없음)", "",
       "- 시드 5~9, 보고서 분할 72/8/20, 관측 기법 제외 평가, 희소는 학습 빈도 20 미만",
       "- 기준 모델은 P1과 P2에서 전체 R@20 최고인 Mult-VAE, P3에서 희소 R@20 최고인 BPR",
       "- 차이는 KR-EASE 빼기 기준 모델. 신뢰구간은 시드별 테스트 보고서 paired bootstrap 1,000회, Holm 보정은 표 안 비교 전체",
       "- 시드 표준편차와 부호 개수는 시드별 값에서 계산. bootstrap 구간은 시드 사이 변동을 담지 않음",
       "- 생성 스크립트 `src/eval/make_strongref.sh`, `src/eval/factsheet_strongref.py`", ""]
for P, ref, tab in CASES:
    rows = list(csv.DictReader(open(ROOT / f"results/tables/{tab}.csv")))
    out += [f"## {P} 기준 모델 {NAMES[ref]}", "",
            "| 모델 | 기준 | R@20 | 희소 R@20 | R@20 차이 [95% CI] | Holm p | 희소 차이 [95% CI] | Holm p | 시드별 R@20 차이 평균 (sd) | R@20 앞선 시드 | 시드별 희소 차이 평균 (sd) | 희소 앞선 시드 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        m, c = r["model"], r["criterion"]
        if m == ref:
            out.append(f"| {NAMES.get(m, m)} | {c} | {float(r['R@20']):.3f} | {float(r['tailR@20<20']):.3f} | 기준 모델 | | | | | | | |")
            continue
        d20 = np.array([summ(P, s, m, c)["R@20"] - summ(P, s, ref, "overall")["R@20"] for s in SEEDS])
        dt = np.array([summ(P, s, m, c)["tailR@20<20"] - summ(P, s, ref, "overall")["tailR@20<20"] for s in SEEDS])
        ph = lambda k: "<0.001" if float(r[k]) < 0.001 else f"{float(r[k]):.3f}"
        out.append(f"| {NAMES.get(m, m)} | {c} | {float(r['R@20']):.3f} | {float(r['tailR@20<20']):.3f} | "
                   f"{f(r['d_R@20'])} [{f(r['d_R@20_lo'])}, {f(r['d_R@20_hi'])}] | {ph('pholm_R@20')} | "
                   f"{f(r['d_tailR@20<20'])} [{f(r['d_tailR@20<20_lo'])}, {f(r['d_tailR@20<20_hi'])}] | {ph('pholm_tailR@20<20')} | "
                   f"{d20.mean():+.3f} ({d20.std(ddof=1):.3f}) | {(d20 > 0).sum()} / 5 | {dt.mean():+.3f} ({dt.std(ddof=1):.3f}) | {(dt > 0).sum()} / 5 |")
    out += ["", f"원본 `results/tables/{tab}.csv`", ""]
(ROOT / "results/factsheets/E2b_strong_ref.md").write_text("\n".join(out))
print("\n".join(out))
