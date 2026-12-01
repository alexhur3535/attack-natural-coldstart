"""Factsheet E11. Score-level fusion and matched-ridge controls against KR-EASE (post hoc, 11/20).
Paired bootstrap from aggregate.py csv, per-seed means and signs from results/runs json.
usage. bin/py src/eval/factsheet_e11.py"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES = {"krease_th": "KR-EASE", "fusion_th": "점수 결합 (EASE + 사전 정보)", "ease_mr": "EASE (λ+μ, 같은 γ)",
         "ease": "EASE", "content_th": "Prior only", "krease_th@prop": "KR-EASE + cold prop"}


def runs(P, seeds, m, c, mode, key):
    out = []
    for s in seeds:
        d = json.load(open(ROOT / f"results/runs/{P}/seed{s}/{m}__{c}.json"))["summary"][mode]
        out.append(d[key])
    return np.array(out)


def ph(x):
    x = float(x)
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def block(title, tab, P, seeds, mode, ref, refc, metric_cols):
    rows = list(csv.DictReader(open(ROOT / f"results/tables/{tab}.csv")))
    head = "| 모델 | 기준 | " + " | ".join(lbl for lbl, _ in metric_cols) + " | R@20 차이 [95% CI] | Holm p | 희소 차이 [95% CI] | Holm p | R@20 시드 부호 (KR-EASE 쪽이 높은 시드) | 희소 시드 부호 |"
    out = [f"## {title}", "", head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        m, c = r["model"], r["criterion"]
        vals = " | ".join(f"{float(r[k]):.3f}" for _, k in metric_cols)
        if m == ref and c == refc:
            out.append(f"| {NAMES.get(m, m)} | {c} | {vals} | 기준 모델 | | | | | |")
            continue
        s20 = runs(P, seeds, ref, refc, mode, "R@20") - runs(P, seeds, m, c, mode, "R@20")
        st = runs(P, seeds, ref, refc, mode, "tailR@20<20") - runs(P, seeds, m, c, mode, "tailR@20<20")
        f = lambda k: f"{float(r[k]):+.3f}"
        out.append(f"| {NAMES.get(m, m)} | {c} | {vals} | {f('d_R@20')} [{f('d_R@20_lo')}, {f('d_R@20_hi')}] | {ph(r['pholm_R@20'])} | "
                   f"{f('d_tailR@20<20')} [{f('d_tailR@20<20_lo')}, {f('d_tailR@20<20_hi')}] | {ph(r['pholm_tailR@20<20'])} | "
                   f"{(s20 > 0).sum()} / {len(seeds)} | {(st > 0).sum()} / {len(seeds)} |")
    return out + ["", f"차이는 각 모델 빼기 기준 모델. 원본 `results/tables/{tab}.csv`", ""]


S = [5, 6, 7, 8, 9]
MC = [("R@20", "R@20"), ("희소 R@20", "tailR@20<20"), ("희소 R@20 (빈도<5)", "tailR@20<5"), ("Cov@20", "Cov@20")]
out = ["# E11 점수 결합 기준선과 릿지 맞춘 EASE (사후 추가, 2026-11-20)", "",
       "- 외부 리뷰 뒤 사용자 승인으로 추가. 설계는 튜닝과 테스트 전에 audit note로 사전 등록, 다른 모델의 테스트 결과를 본 뒤의 추가이므로 사후 분석으로 표시",
       "- 점수 결합 fusion_th. 점수 = z(obs·B_EASE(λ)) + β·z(obs·P_th) − γ·log(학습 빈도+1). λ는 같은 시드 EASE의 검증 선택값, β {0.1, 0.2, 0.3, 0.5, 1.0} × γ {0, 0.05, 0.1, 0.2} 20개 설정을 검증셋에서 선택. 사전 정보 P는 KR-EASE와 같은 th",
       "- 릿지 맞춘 EASE ease_mr. 잠긴 KR-EASE 선택의 λ+μ와 같은 γ로 EASE만 학습 (탐색 없음). B_KR(λ, μ) = B_EASE(λ+μ) + 사전 정보 보정항 이므로 보정항의 몫을 따로 봄",
       "- 격자 끝 점검에서 이동 규칙에 걸린 축 없음 (audit note). 신뢰구간은 시드별 테스트 보고서 paired bootstrap 1,000회, Holm 보정은 표 안 비교 전체",
       "- 시드 부호는 기준 모델(KR-EASE) 값이 더 높은 시드 수",
       "- 생성 스크립트 `src/eval/make_e11.sh`, `src/eval/factsheet_e11.py`", ""]
for P in ["P1", "P2", "P3", "P0"]:
    mode = "excl"
    for crit in ["overall", "tail"]:
        tab = f"E11_{P}{'_excl' if P == 'P0' else ''}_{crit}"
        out += block(f"{P} 선택 기준 {crit} (기준 모델 KR-EASE {crit}{', 평가 excl' if P == 'P0' else ''})", tab, P, S, mode, "krease_th", crit, MC)
P4C = [("Cold R@20", "R@20"), ("Cold R@50", "R@50")]
rows_all = {(r["model"], r["criterion"]): r for r in csv.DictReader(open(ROOT / "results/tables/E11_P4_all.csv"))}
blk = block("P4 콜드 기법 (시드 10~14, 기준 모델 KR-EASE + cold prop, 콜드 정답만)", "E11_P4", "P4", [10, 11, 12, 13, 14], "excl", "krease_th@prop", "overall", P4C)
out += blk
out += ["P4 전체 정답 R@20 (같은 모델, 콜드와 웜 모두)", "", "| 모델 | All R@20 | 차이 [95% CI] | Holm p |", "|---|---|---|---|"]
for (m, c), r in rows_all.items():
    d = "기준 모델" if m == "krease_th@prop" else f"{float(r['d_R@20']):+.3f} [{float(r['d_R@20_lo']):+.3f}, {float(r['d_R@20_hi']):+.3f}]"
    p = "" if m == "krease_th@prop" else ph(r["pholm_R@20"])
    out.append(f"| {NAMES.get(m, m)} | {float(r['R@20']):.3f} | {d} | {p} |")
out += ["", "원본 `results/tables/E11_P4_all.csv`", ""]
(ROOT / "results/factsheets/E11_controls.md").write_text("\n".join(out))
print("\n".join(out))
