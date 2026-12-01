"""Write results/factsheets/E4_ablation.md, E6_leakage.md, E8_sensitivity.md from the CSVs in
results/tables (numbers copied, no recomputation). Fails if a colon or semicolon slips in.

usage. bin/py src/eval/factsheet_e4e6e8.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.factsheet_table import render  # noqa: E402

T = ROOT / "results" / "tables"
F = ROOT / "results" / "factsheets"
PRIORS = [
    "- 사전 정보 이름. txt 기법 설명 TF-IDF 유사도, hier 상위 기법과 하위 기법 계층, tac 같은 전술, dc 같은 데이터 구성요소, "
    "mit 같은 완화책, use 사용 관계 그래프(행위자와 기법) 공출현, emb bge-m3 설명 임베딩 유사도",
    "- th는 txt와 hier를 반씩, all은 txt hier tac dc mit 다섯 개를 같은 가중치로 섞음, all-X는 all에서 X를 뺀 것, eh는 emb와 hier",
    "- use는 출처 인식 버전(평가 보고서 URL만 인용하는 사용 관계를 뺌), useleak은 빼지 않은 버전",
    "- 각 원천 행렬은 행별 상위 50개로 희소화하고 행 정규화. 원천이 없는 행은 합이 1보다 작음",
]
COMMON = [
    "- 시드 5~9, 분할 72/8/20, 관측 기법을 순위에서 빼는 평가(excl), 각 시드의 선택 설정은 `data/locked/`",
    "- 신뢰구간은 시드별 테스트 보고서 재표집 bootstrap 1,000회, 차이는 같은 표집의 paired bootstrap, Holm 보정은 표 하나 안의 비교 전체",
    "- 희소는 학습 빈도 20 미만 기법. 기준 overall은 검증 R@20 최대, tail은 검증 R@20 손실 0.01 이내에서 검증 희소 R@20 최대",
]


def p(x):
    return "<0.001" if float(x) < 0.001 else f"{float(x):.3f}"


def check(path):
    bad = [i + 1 for i, line in enumerate(path.read_text().splitlines()) if ":" in line or ";" in line]
    if bad:
        sys.exit(f"forbidden punctuation in {path} lines {bad}")
    print("wrote", path)


def e4():
    out = ["# E4 지식 원천 ablation (P1, P2)", "", *COMMON, *PRIORS,
           "- KR-EASE 격자는 핸드오프 5절 고정 (lam 5개, mu 5개, gamma 4개). 격자 끝 선택은 `src/eval/edge_report.py`로 확인, 넓히지 않음",
           "- 생성 스크립트 `src/eval/factsheet_e4e6e8.py`", ""]
    n = 1
    for P in ("P1", "P2"):
        for kind, ref, title in (("add", "ease", "하나씩 추가 (기준 모델 ease)"),
                                 ("loo", "krease_all", "하나씩 제거 (기준 모델 krease_all)")):
            for c in ("overall", "tail"):
                out += [f"## 표 {n}. {P} {title}, 선택 기준 {c}", "", render(str(T / f"E4_{P}_{kind}_{c}.csv")), ""]
                n += 1
    path = F / "E4_ablation.md"
    path.write_text("\n".join(out).replace(str(ROOT) + "/", ""))
    check(path)


def e6():
    out = ["# E6 사용 관계 그래프 누수 분석 (P1, P2)", "", *COMMON, *PRIORS,
           "- URL 공유는 테스트 보고서의 URL 하나 이상이 ATT&CK 20.1 uses 관계의 인용 URL에 있는 경우 (`src/eval/e6_urlsplit.py`)",
           "- 생성 스크립트 `src/eval/factsheet_e4e6e8.py`", ""]
    n = 1
    for P in ("P1", "P2"):
        for c in ("overall", "tail"):
            out += [f"## 표 {n}. {P} 사용 관계 사전 정보 비교 (기준 모델 ease), 선택 기준 {c}", "",
                    render(str(T / f"E6_{P}_{c}.csv")), ""]
            n += 1
    for P in ("P1", "P2"):
        for c in ("overall", "tail"):
            rows = list(csv.DictReader(open(T / f"E6_{P}_urlsplit_{c}.csv")))
            m = [r for r in rows if r["kind"] == "model"]
            out += [f"## 표 {n}. {P} URL 공유 여부로 나눈 성능, 선택 기준 {c}", "",
                    "| 모델 | 집단 | 시드당 보고서 | 희소 대상 보고서 | R@20 [95% CI] | 희소 R@20 [95% CI] |",
                    "|---|---|---|---|---|---|"]
            for r in m:
                out.append(f"| {r['model']} | {r['group']} | {float(r['n_reports_per_seed']):.1f} | "
                           f"{float(r['n_tail_reports_per_seed']):.1f} | {float(r['R@20']):.3f} [{float(r['R@20_lo']):.3f}, "
                           f"{float(r['R@20_hi']):.3f}] | {float(r['tailR@20<20']):.3f} [{float(r['tailR@20<20_lo']):.3f}, "
                           f"{float(r['tailR@20<20_hi']):.3f}] |")
            out += ["", "| 비교 (앞 빼기 뒤) | 집단 | R@20 차이 [95% CI] | Holm p | 희소 차이 [95% CI] | Holm p |",
                    "|---|---|---|---|---|---|"]
            for r in rows:
                if r["kind"] != "pair":
                    continue
                out.append(f"| {r['model']} | {r['group']} | {float(r['d_R@20']):+.3f} [{float(r['d_R@20_lo']):.3f}, "
                           f"{float(r['d_R@20_hi']):.3f}] | {p(r['pholm_R@20'])} | {float(r['d_tailR@20<20']):+.3f} "
                           f"[{float(r['d_tailR@20<20_lo']):.3f}, {float(r['d_tailR@20<20_hi']):.3f}] | "
                           f"{p(r['pholm_tailR@20<20'])} |")
            out += ["", f"원본 `results/tables/E6_{P}_urlsplit_{c}.csv`, Holm 보정은 이 표의 비교 전체", ""]
            n += 1
    path = F / "E6_leakage.md"
    path.write_text("\n".join(out).replace(str(ROOT) + "/", ""))
    check(path)


def e8():
    rows = list(csv.DictReader(open(T / "E8_P1_sweep.csv")))
    mus = list(dict.fromkeys(r["mu"] for r in rows))
    gs = list(dict.fromkeys(r["gamma"] for r in rows))
    lam = {}
    for r in csv.DictReader(open(T / "E8_P1_sweep_per_seed.csv")):
        lam.setdefault(r["seed"], f"{float(r['lam']):g}")
    out = ["# E8 mu, gamma 민감도 (P1 테스트)", "",
           "- 잠긴 krease_th 모델의 분석 (선택에 쓰지 않음), lam은 시드별 잠긴 전체 기준 선택값 (시드 5~9 순 "
           + ", ".join(lam[s] for s in sorted(lam)) + ")",
           "- mu=0은 사전 정보 없는 EASE (같은 lam), gamma는 점수에서 gamma·log(학습 빈도+1)을 빼는 인기도 감점",
           "- mu 1000, 2000과 gamma 0.3, 0.5는 튜닝 격자 밖 값 (민감도 분석에만 사용)",
           "- 값은 시드 5개 평균, 괄호는 시드 간 표준편차, 감사 기록 event sensitivity",
           "- 생성 스크립트 `src/eval/e8_sweep.py`, `src/eval/factsheet_e4e6e8.py`", ""]
    for key, title in (("R@20", "R@20"), ("tailR@20<20", "희소 R@20 (빈도<20)"), ("tailR@20<5", "희소 R@20 (빈도<5)"),
                       ("Cov@20", "Cov@20")):
        out += [f"## {title}", "", "| mu \\ gamma | " + " | ".join(f"{float(g):g}" for g in gs) + " |",
                "|" + "---|" * (len(gs) + 1)]
        for mu in mus:
            cells = [f"{float(r[key]):.3f} ({float(r[key + '_sd']):.3f})" for g in gs for r in rows
                     if r["mu"] == mu and r["gamma"] == g]
            out.append(f"| {float(mu):g} | " + " | ".join(cells) + " |")
        out.append("")
    path = F / "E8_sensitivity.md"
    path.write_text("\n".join(out).replace(str(ROOT) + "/", ""))
    check(path)


e4()
e6()
e8()
