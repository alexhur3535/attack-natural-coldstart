"""Factsheet for E13 to E17 (post hoc analyses requested 2026-11-21). Reads results/tables/E13_* to E17_*.
usage. bin/py src/eval/factsheet_e13_e17.py  -> results/factsheets/E13_E17_analysis.md"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402

T = C.ROOT / "results" / "tables"
rd = lambda n: list(csv.DictReader(open(T / n)))  # noqa: E731
f3 = lambda x: f"{float(x):.3f}"  # noqa: E731
NM = {"krease_th": "KR-EASE", "krease_th@tail": "KR-EASE 희소 기준", "ease": "EASE", "ease_mr": "EASE(lam+mu)",
      "multvae": "Mult-VAE", "lightgcn": "LightGCN", "iknn": "ItemKNN", "bpr": "BPR", "fusion_th": "점수 결합 20",
      "fusion100_th": "점수 결합 100", "krease_txt": "KR-EASE 설명문만", "krease_hier": "KR-EASE 계층만",
      "shuf_mean": "섞은 사전 평균 (3회)", "krease_thshuf0": "섞은 사전 0", "krease_thshuf1": "섞은 사전 1",
      "krease_thshuf2": "섞은 사전 2", "ease_pop": "EASE+인기도 보정", "wmf": "WMF", "tie_wals": "TIE WALS",
      "pop": "인기도"}
L = ["# E13~E17 추가 분석 (사후 분석, 시드 5~9 테스트)", "",
     "- 2026-11-21 사용자 요청(외부 검토 계획)에 따라 실행. 다섯 분석 모두 테스트 전에 audit_log에 사전 등록, E13 결과 뒤 E14~E16 보완 등록 한 건",
     "- 희소는 Xfit 빈도 20 미만. 신뢰구간과 쌍 비교는 시드별 테스트 보고서 재표집 bootstrap 1,000회, Holm 보정",
     "- 생성 스크립트 `src/eval/e13_ontology.py`, `e14_influence.py`, `e15_e16.py`, `aggregate.py`(E17), 이 factsheet는 `factsheet_e13_e17.py`",
     "", "## E13 계층 관계를 고려한 평가 (실험 A)", "",
     "- 분류 기준. 숨긴 희소 정답 j와 같은 보고서의 관측 기법 사이 관계. PC는 상위 기법과 하위 기법 관계, SIB는 같은 상위 기법 아래 형제, UNR은 둘 다 아님",
     "- F1은 PC 정답을 빼고, F2는 PC와 SIB 정답을 빼고 다시 계산한 희소 R@20 (순위는 그대로)", "",
     "### 표 E13-1. 희소 정답 구성 (시드 5~9 합계)", "", "| 프로토콜 | PC | SIB | UNR | 합계 |", "|---|---|---|---|---|"]
comp = rd("E13_composition.csv")
for p in ("P1", "P2", "P3"):
    rr = [r for r in comp if r["protocol"] == p]
    s = {k: sum(int(r[k]) for r in rr) for k in ("PC", "SIB", "UNR", "rare_targets")}
    L.append(f"| {p} | {s['PC']} ({s['PC'] / s['rare_targets']:.1%}) | {s['SIB']} ({s['SIB'] / s['rare_targets']:.1%}) | "
             f"{s['UNR']} ({s['UNR'] / s['rare_targets']:.1%}) | {s['rare_targets']} |")
L += ["", "### 표 E13-2. KR-EASE만 맞힌 사례와 EASE만 맞힌 사례의 관계 구성 (전체 기준, 상위 20)", "",
      "| 프로토콜 | 방향 | PC | SIB | UNR | 합계 |", "|---|---|---|---|---|---|"]
for r in rd("E13_cases.csv"):
    L.append(f"| {r['protocol']} | {'KR-EASE만' if r['direction'] == 'a_only' else 'EASE만'} | {r['PC']} | {r['SIB']} | "
             f"{r['UNR']} | {r['total']} |")
L += ["", "### 표 E13-3. 희소 R@20 원값, F1, F2와 관계별 적중률 (정답 단위 hit@20)", "",
      "| 프로토콜 | 모델 | 희소 R@20 | F1 | F2 | hit PC | hit SIB | hit UNR |", "|---|---|---|---|---|---|---|---|"]
for r in rd("E13_ontology.csv"):
    if r["model"] in ("pop", "tie_wals", "wmf"):
        continue
    L.append(f"| {r['protocol']} | {NM.get(r['model'], r['model'])} | {f3(r['all'])} | {f3(r['F1'])} | {f3(r['F2'])} | "
             f"{r['hit20_PC'] and f3(r['hit20_PC']) or '없음'} | {r['hit20_SIB'] and f3(r['hit20_SIB']) or '없음'} | "
             f"{f3(r['hit20_UNR'])} |")
L += ["", "### 표 E13-4. 쌍 비교 (a에서 b를 뺀 값, Holm은 프로토콜과 지표별 6쌍 안에서)", "",
      "| 프로토콜 | 지표 | a | b | 차이 [95% CI] | Holm p | a가 높은 시드 |", "|---|---|---|---|---|---|---|"]
for r in rd("E13_ontology_pairs.csv"):
    if r["metric"] in ("all", "F1", "F2") and r["protocol"] != "P3":
        L.append(f"| {r['protocol']} | {r['metric'].replace('all', '원값')} | {NM.get(r['a'], r['a'])} | "
                 f"{NM.get(r['b'], r['b'])} | {r['diff']} [{r['lo']}, {r['hi']}] | {r['holm_p']} | {r['seeds_a_gt_b']} |")
L += ["", "- P3에는 PC와 SIB 희소 정답이 없어 F1, F2가 원값과 같다",
      "- 사전 등록한 판정 규칙(F2에서 KR-EASE와 EASE 차이가 P1과 P2 모두 Holm p 0.05 미만이면 유지)으로는 유지되지 않음",
      "- F1m, F2m(뺀 정답을 후보에서도 제거)은 `E13_ontology.csv`에 있고 F1, F2와의 차이는 모든 모델에서 0.003 이하", "",
      "### 표 E13-5. 설명문만 쓴 사전의 탐색 비교 (사전 등록 검정 아님, 보완 등록에서 탐색으로 명시)", "",
      "| 프로토콜 | 지표 | b | 설명문만 | b 값 | 차이 [95% CI] | Holm p |", "|---|---|---|---|---|---|---|"]
for r in rd("E13_txt_explore.csv"):
    L.append(f"| {r['protocol']} | {r['metric']} | {NM[r['b']]} | {r['a_value']} | {r['b_value']} | "
             f"{r['diff']} [{r['lo']}, {r['hi']}] | {r['holm_p']} |")
L += ["", "## E14 사전 정보 도달과 점수 변화 (실험 B)", "",
      "- c는 관측 기법에서 정답으로 가는 P_th 질량의 합. Delta는 식 (3)의 지식 항이 정답 점수에 더한 값",
      "- 구간 경계 t는 P1 양수 c의 중앙값으로 고정하고 P2, P3에도 그대로 적용",
      "- 이득은 같은 정답에서 KR-EASE hit@20에서 EASE(lam+mu) hit@20을 뺀 값", ""]
B = rd("E14_bins.csv")
t = B[0]["t"]
L += [f"- t = {float(t):.4f}", "", "### 표 E14-1. 구간별 결과",
      "", "| 프로토콜 | 범위 | 구간 | 정답 수 (비율) | KR-EASE hit | EASE(lam+mu) hit | EASE hit | 이득 [95% CI] | 순위 오름 비율 | Delta 양수 비율 | 2단계 도달 |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
BN = {"c=0": "c 0", "weak": "약함", "strong": "강함"}
for r in B:
    if r["bin"] in BN and r["protocol"] in ("P1", "P2", "P3"):
        hop = f"{float(r['share_hop2']):.1%}" if r["share_hop2"] else ""
        L.append(f"| {r['protocol']} | {'전체' if r['scope'] == 'all' else 'UNR만'} | {BN[r['bin']]} | {r['n']} "
                 f"({float(r['share_of_targets']):.1%}) | {f3(r['hit20_kr'])} | {f3(r['hit20_mr'])} | {f3(r['hit20_ease'])} | "
                 f"{r['gain_kr_mr']} [{r['gain_lo']}, {r['gain_hi']}] | {float(r['share_rank_up']):.1%} | "
                 f"{float(r['share_delta_pos']):.1%} | {hop} |")
L += ["", "### 표 E14-2. 순위 상관과 프로토콜 간 같은 구간 비교", "", "| 항목 | 값 |", "|---|---|"]
for r in B:
    if r["bin"] == "spearman":
        L.append(f"| {r['protocol']} Spearman (c, 순위 이득) | {r['gain_kr_mr'].split()[1]} |")
        L.append(f"| {r['protocol']} Spearman (Delta, 순위 이득) | {r['gain_lo'].split()[1]} |")
for r in B:
    if r["protocol"].startswith("P1-"):
        L.append(f"| {r['protocol']} 이득 차이, {'전체' if r['scope'] == 'all' else 'UNR만'}, {BN[r['bin']]} | "
                 f"{r['gain_kr_mr']} [{r['gain_lo']}, {r['gain_hi']}] |")
L += ["", "- 강함 구간에는 P1의 PC 136개 전부와 SIB 180개 중 179개가 들어 있다",
      "- 잠긴 P3 KR-EASE의 mu는 시드별 10, 10, 50, 0, 100", "",
      "## E15 빈도를 맞춰 섞은 사전 (실험 C)", "",
      "- 빈도 구간(5, 20, 100, 500 경계) 안에서 기법 이름표를 바꿔 P_th의 행별 연결 수와 가중치 분포를 그대로 두고 이웃만 바꿈. 세 번 뽑음",
      "- 섞은 사전도 KR-EASE와 같은 100개 설정으로 검증셋 튜닝", "",
      "### 표 E15-1. 결과", "", "| 프로토콜 | 선택 기준 | 모델 | R@20 | 희소 R@20 | 빈도 5 미만 R@20 | F2 |", "|---|---|---|---|---|---|---|"]
for r in rd("E15_shuffle.csv"):
    if r["model"].startswith("krease_thshuf"):
        continue
    L.append(f"| {r['protocol']} | {'전체' if r['criterion'] == 'overall' else '희소'} | {NM.get(r['model'], r['model'])} | "
             f"{f3(r['R@20'])} | {f3(r['tailR@20<20'])} | {f3(r['tailR@20<5'])} | {f3(r['F2'])} |")
L += ["", "- EASE 행은 두 기준 모두 EASE 전체 기준 실행", "",
      "### 표 E15-2. KR-EASE와 섞은 사전 평균의 차이 (Holm은 프로토콜, 기준, 지표별 4쌍 안에서)", "",
      "| 프로토콜 | 선택 기준 | 지표 | 차이 [95% CI] | Holm p | KR-EASE가 높은 시드 |", "|---|---|---|---|---|---|"]
MK = {"R@20": "R@20", "tailR@20<20": "희소 R@20", "tailR@20<5": "빈도 5 미만", "F2": "F2"}
for r in rd("E15_shuffle_pairs.csv"):
    if r["b"] == "shuf_mean":
        L.append(f"| {r['protocol']} | {'전체' if r['criterion'] == 'overall' else '희소'} | {MK[r['metric']]} | "
                 f"{r['diff']} [{r['lo']}, {r['hi']}] | {r['holm_p']} | {r['seeds_a_gt_b']} |")
L += ["", "- 각 섞은 사전과의 개별 비교는 `E15_shuffle_pairs.csv`", "",
      "## E16 P3 무작위 관측 대조 (P3R)", "",
      "- P3와 같은 보고서, 같은 관측 개수. 관측 기법만 전술과 무관하게 무작위로 고름",
      "- EASE와 KR-EASE를 P3R 검증셋에서 튜닝 (lam 1000 상한 선택, 차이 0.014로 P3와 같은 처리)", "",
      "### 표 E16-1. KR-EASE에서 EASE를 뺀 값", "", "| 프로토콜 | 비교 | 지표 | KR-EASE | EASE | 차이 [95% CI] | p |",
      "|---|---|---|---|---|---|---|"]
for r in rd("E16_p3r.csv"):
    if r["row"].startswith("krease"):
        L.append(f"| {r['protocol']} | {'전체 기준' if '@overall' in r['row'] else '희소 기준'} | {MK[r['metric']]} | "
                 f"{r['kr']} | {r['ease']} | {r['value']} [{r['lo']}, {r['hi']}] | {r['p']} |")
L += ["", "- p는 단일 비교 bootstrap p (보정 없음)", "", "### 표 E16-2. P3R 도달률과 지식만 쓴 점수", "",
      "| 항목 | 값 |", "|---|---|"]
for r in rd("E16_p3r.csv"):
    if r["row"] == "reach":
        L.append(f"| 숨긴 희소 정답 도달률 | {float(r['value']):.3f} ({r['kr']}) |")
    if r["row"] == "knowledge_only_th":
        L.append(f"| 지식만 {MK[r['metric']]} | {r['value']} [{r['lo']}, {r['hi']}] |")
L += ["| 비교값 P3 도달률, P1 도달률 | 0.407, 0.756 (E12) |", "",
      "## E17 설정 수를 맞춘 점수 결합 (실험 D)", "",
      "- 점수 결합의 lam도 함께 튜닝해 KR-EASE와 같은 100개 설정. beta 1.0은 한 번도 선택되지 않아 격자 이동 없음", "",
      "### 표 E17-1. 결과와 KR-EASE 대비 차이", "",
      "| 프로토콜 | 선택 기준 | 모델 | R@20 | 희소 R@20 | 빈도 5 미만 | 희소 차이 [95% CI] | Holm p (R@20, 희소) |",
      "|---|---|---|---|---|---|---|---|"]
for p in ("P1", "P2"):
    for c in ("overall", "tail"):
        for r in rd(f"E17_{p}_{c}.csv"):
            d = "" if r["model"] == "krease_th" else f"{r['d_tailR@20<20']} [{r['d_tailR@20<20_lo']}, {r['d_tailR@20<20_hi']}]"
            h = "" if r["model"] == "krease_th" else f"{float(r['pholm_R@20']):.3f}, {float(r['pholm_tailR@20<20']):.3f}"
            L.append(f"| {p} | {'전체' if c == 'overall' else '희소'} | {NM[r['model']]} | {f3(r['R@20'])} | "
                     f"{f3(r['tailR@20<20'])} | {f3(r['tailR@20<5'])} | {d} | {h} |")
L += ["", "- 점수 결합 20은 11/20의 기존 결과(lam을 EASE 선택값으로 고정, 20개 설정)이며 값은 바뀌지 않았다"]
(C.ROOT / "results" / "factsheets" / "E13_E17_analysis.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
