"""Write results/factsheets/E3_bins.md and E10_cases.md from results/tables (numbers copied, no
recomputation). Fails if a colon or semicolon slips in.

usage. bin/py src/eval/factsheet_e3e10.py
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T, F = ROOT / "results" / "tables", ROOT / "results" / "factsheets"
LABEL = {"krease_th": "KR-EASE", "lightgcn": "LightGCN", "multvae": "Mult-VAE", "ease": "EASE", "bpr": "BPR",
         "ease_pop": "EASE + pop", "iknn": "ItemKNN", "wmf": "WMF", "pop": "Pop"}


def check(path):
    bad = [i + 1 for i, line in enumerate(path.read_text().splitlines()) if ":" in line or ";" in line]
    if bad:
        sys.exit(f"forbidden punctuation in {path} lines {bad}")
    print("wrote", path)


def e3():
    out = ["# E3 학습 빈도 구간별 재현율, 커버리지, 평균 추천 인기도 (P1, P2)", "",
           "- 시드 5~9, 분할 72/8/20, 관측 기법을 순위에서 빼는 평가(excl), 잠긴 설정의 저장된 상위 50개 목록으로 계산",
           "- 구간은 학습 빈도 기준 5 미만, 5~19, 20~99, 100~499, 500 이상. 값은 구간에 속한 숨긴 정답 중 상위 20개 안에 든 비율",
           "- 신뢰구간은 시드별 테스트 보고서 재표집 bootstrap 1,000회",
           "- Cov@20은 상위 20개에 한 번이라도 나온 기법 비율, AvgPop@20은 상위 20개 기법의 평균 학습 빈도 (E2 표에서 옮김)",
           "- 그림 F2 `results/figures/F2_tail.pdf` (`src/figures/f2_tail.py`)",
           "- 생성 스크립트 `src/eval/e3_bins.py`, `src/eval/factsheet_e3e10.py`", ""]
    n = 1
    for P in ("P1", "P2"):
        p = T / f"E3_{P}_bins.csv"
        if not p.exists():
            continue
        rows = list(csv.DictReader(open(p)))
        keys = list(dict.fromkeys((r["model"], r["criterion"]) for r in rows))
        bins = list(dict.fromkeys(r["bin"] for r in rows))
        tps = {r["bin"]: float(r["targets_per_seed"]) for r in rows}
        head = ["구간", "시드당 정답 수"] + [f"{LABEL.get(m, m)} ({c})" for m, c in keys]
        out += [f"## 표 {n}. {P} 구간별 R@20 [95% CI]", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for b in bins:
            cells = []
            for m, c in keys:
                r = next(x for x in rows if x["model"] == m and x["criterion"] == c and x["bin"] == b)
                cells.append(f"{float(r['recall']):.3f} [{float(r['lo']):.3f}, {float(r['hi']):.3f}]")
            out.append(f"| {b} | {tps[b]:.1f} | " + " | ".join(cells) + " |")
        n += 1
        e2 = T / f"E2_{P}.csv"
        if e2.exists():
            er = {(r["model"], r["criterion"]): r for r in csv.DictReader(open(e2))}
            out += ["", f"## 표 {n}. {P} 커버리지와 평균 추천 인기도", "", "| 모델 | 기준 | Cov@20 | AvgPop@20 |", "|---|---|---|---|"]
            for (m, c), r in er.items():
                out.append(f"| {LABEL.get(m, m)} | {c} | {float(r['Cov@20']):.3f} | {float(r['AvgPop@20']):.1f} |")
            n += 1
        out.append("")
    path = F / "E3_bins.md"
    path.write_text("\n".join(out) + "\n")
    check(path)


def e10():
    s = json.loads((T / "E10_P1_cases_summary.json").read_text())
    rows = list(csv.DictReader(open(T / "E10_P1_cases.csv")))
    out = ["# E10 사례 (P1, KR-EASE 대 EASE)", "",
           f"- 시드 {s['seeds'][0]}~{s['seeds'][-1]}, 선택 기준 {s['criterion']}, 상위 {s['k']}개, 희소는 학습 빈도 {s['rare_threshold']} 미만",
           "- 사례 정의는 숨긴 희소 정답이 KR-EASE 상위 20개 안에 있고 EASE 상위 20개 밖에 있는 경우. 테스트 점수를 새로 계산하지 않고 저장된 상위 50개 목록만 사용",
           "- 예시 추출 규칙은 사례를 보기 전에 정함. numpy default_rng(2026)로 섞은 순서에서 보고서와 정답 기법이 겹치지 않는 처음 3개",
           "- 생성 스크립트 `src/eval/e10_cases.py`, `src/eval/factsheet_e3e10.py`", "",
           "## 표 1. 개수", "", "| 항목 | 값 |", "|---|---|",
           f"| 희소 정답 전체 (시드 5개 합) | {s['rare_targets_total']} |",
           f"| KR-EASE만 맞힘 | {s['a_only_hits']} |",
           f"| EASE만 맞힘 | {s['b_only_hits']} |",
           f"| KR-EASE만 맞힌 사례 중 정답과 같은 상위 기법 ID를 가진 관측 기법이 있는 사례 | {s['a_only_same_base_technique']} |",
           f"| KR-EASE만 맞힌 사례의 관측 기법 수 중앙값 | {s['a_only_median_observed']:g} |",
           f"| 테스트 보고서 관측 기법 수 평균 | {s['test_mean_observed']:.2f} |",
           f"| 테스트 보고서 관측 기법 수 중앙값 | {s['test_median_observed']:g} |", "",
           "## 표 2. 예시 3개", "",
           "| 시드 | 보고서 id | 출처 | 관측 수 | 숨긴 수 | 정답 기법 | 정답 학습 빈도 | KR-EASE 순위 | EASE 순위 | 사전 정보 연결 상위 (가중치) | 관측 기법 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['seed']} | {r['report_id']} | {r['origin']} | {r['n_observed']} | {r['n_hidden']} | {r['target']} | "
                   f"{r['target_train_freq']} | {r['rank_krease_th']} | {r['rank_ease']} | {r['top_prior_links']} | {r['observed']} |")
    path = F / "E10_cases.md"
    path.write_text("\n".join(out) + "\n")
    check(path)


e3()
e10()
