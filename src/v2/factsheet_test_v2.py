"""Test-seed factsheet after the v2 freeze (seeds 20-24, numbers only, no paper sentences).
Reads results/v2/test, results/v2/tables (aggregate_v2.py), results/v2/kd and results/v2/test_attrib.
usage. bin/py src/v2/factsheet_test_v2.py  -> results/v2/factsheets/test_v2.md
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

D = ROOT / "results/v2/test"
T = ROOT / "results/v2/tables"
A = ROOT / "results/v2/test_attrib"
OUT = ROOT / "results/v2/factsheets/test_v2.md"
SEEDS = (20, 21, 22, 23, 24)
RELS = ("txt", "hier", "tac", "dc", "mit", "emb")


def main_rows(proto):
    f = T / f"main_{proto}.csv"
    if not f.exists():
        return {}
    return {(r["model"], r["criterion"]): r for r in csv.DictReader(open(f))}


def cell(r, k):
    if not r or not r.get(k):
        return ""
    v = float(r[k])
    if r.get(k + "_lo"):
        return f"{v:.3f} [{float(r[k + '_lo']):.3f}, {float(r[k + '_hi']):.3f}]"
    return f"{v:.3f}"


def table(proto, crits, models, keys, title):
    rows = main_rows(proto)
    head = [f"{c} {k}" for c in crits for k in keys]
    lines = [f"### {title}", "", "| 모델 | " + " | ".join(head) + " | 시드 |", "|---" * (len(head) + 2) + "|"]
    for m in models:
        cells, n = [], 0
        for c in crits:
            r = rows.get((m, c))
            if r:
                n = max(n, int(r["n_seeds"]))
            cells += [cell(r, k) for k in keys]
        if n:
            lines.append(f"| {m} | " + " | ".join(cells) + f" | {n} |")
    return "\n".join(lines) + "\n"


def route_w():
    lines = ["### route 가중치 w 선택 (P1 시험 시드별 검증 선택)", "", "| 시드 | overall | tail |", "|---|---|---|"]
    for s in SEEDS:
        f = D / "P1" / f"seed{s}" / "route.json"
        if f.exists():
            sel = json.loads(f.read_text())["selected"]
            lines.append(f"| {s} | {sel['overall']['w']} | {sel['tail']['w']} |")
    return "\n".join(lines) + "\n"


def families():
    f = T / "families.csv"
    if not f.exists():
        return ""
    rows = list(csv.DictReader(open(f)))
    lines = ["### 사전 등록 검정 F1~F3 (시드 층화 짝 부트스트랩 1000회, 군과 지표 안 Holm)", "",
             "- diff는 a 빼기 b. 구간은 95% 부트스트랩 구간", "",
             "| 군 | 프로토콜 | 지표 | a | b | diff | 95% 구간 | p | Holm p |", "|---" * 9 + "|"]
    for r in rows:
        lines.append(f"| {r['family']} | {r['protocol']} | {r['metric']} | {r['a']} | {r['b']} | {float(r['diff']):+.4f} "
                     f"| [{float(r['lo']):+.4f}, {float(r['hi']):+.4f}] | {float(r['p']):.4f} | {float(r['p_holm']):.4f} |")
    return "\n".join(lines) + "\n"


def kd4():
    f = ROOT / "results/v2/kd/kd4_seeds20_21_22_23_24.csv"
    if not f.exists():
        return ""
    rows = list(csv.DictReader(open(f)))
    keys = [k for k in rows[0] if k not in ("protocol", "seed")]
    lines = ["### KD4 cold 집합 진단 (시험 시드 20~24 평균)", "", "| 프로토콜 | " + " | ".join(keys) + " |",
             "|---" * (len(keys) + 1) + "|"]
    for p in ("P4", "P6", "P5"):
        rs = [r for r in rows if r["protocol"] == p]
        if rs:
            lines.append(f"| {p} | " + " | ".join(f"{np.mean([float(r[k]) for r in rs]):.3f}" for k in keys) + " |")
    return "\n".join(lines) + "\n"


def kd5():
    if not A.exists():
        return ""
    groups = {}
    for f in sorted(A.glob("*.json")):
        o = json.loads(f.read_text())
        groups.setdefault((o["protocol"], o["model"], o["criterion"]), []).append(o)
    if not groups:
        return ""
    lines = ["### KD5 관계별 Shapley 값 (시험 시드 평균, 고정된 검증 선택)", "",
             "- v_all은 여섯 관계 모두, v_none은 지식 없음 (P = 0)", "",
             "| 프로토콜 | 모델 | 기준 | 지표 | 시드 | v_none | v_all | " + " | ".join(RELS) + " |", "|---" * (7 + len(RELS)) + "|"]
    for (p, m, c), os_ in sorted(groups.items()):
        keys = ["R@20", "tailR@20<20"] + (["coldonly_R@10", "cold_R@20"] if p in ("P4", "P5", "P6") else [])
        for k in keys:
            va = [o["v_all"][k] for o in os_ if o["v_all"][k] == o["v_all"][k]]
            if not va:
                continue
            vn = np.mean([o["v_none"][k] for o in os_])
            sh = [np.mean([o["shapley"][k][r] for o in os_]) for r in RELS]
            lines.append(f"| {p} | {m} | {c} | {k} | {len(os_)} | {vn:.3f} | {np.mean(va):.3f} | "
                         + " | ".join(f"{x:+.4f}" for x in sh) + " |")
    return "\n".join(lines) + "\n"


WARM = ["pop", "iknn", "rp3b", "rp3b_kth", "rp3b_kall", "ease", "ease_pop", "edlae", "ease_dan", "krease_th",
        "l3ae_tfidf", "l3ae_bge", "marec", "kplae_nnls", "kplae_uni", "multvae", "route", "hier_rule", "content_th",
        "content_nnls"]
COLD = ["rp3b", "rp3b_kall", "krease_th", "l3ae_bge", "kplae_uni", "kplae_uni_m", "marec", "multvae", "route",
        "krease_th+cal", "kplae_uni+cal", "rp3b_kall+cal", "krease_th+prop", "kplae_uni+prop", "rp3b_kall+prop",
        "hier_rule", "content_th"]
KW = ["R@20", "tailR@20<20", "Cov@20"]
KC = ["R@20", "cold_R@20", "coldonly_R@10"]

if __name__ == "__main__":
    s = ["# v2 시험 시드 factsheet (시드 20~24, 설계 고정 2026-11-29 뒤)", "",
         "- 숫자는 `results/v2/tables/`(aggregate_v2.py)와 `results/v2/test/`에서 `src/v2/factsheet_test_v2.py`로 뽑았다",
         "- 값은 시드 평균, 괄호는 시드 층화 보고서 부트스트랩 95% 구간. Cov@20은 구간 없이 시드 평균",
         "- 동점은 묶음 안 무작위 순서의 기댓값 (ties expected), 개발 시드와 같은 코드 (고정 해시 18개)",
         "- P5 cold는 P4 cold 선택(사전 지정 주 결과), cold_p6는 P6 cold 선택(비교)",
         "- 무작위 coldonly R@10 근사는 P4 0.167, P6와 P5 0.127",
         "- 시험 fold의 cold 정답 보고서는 시드당 P4 249~380개, P6 71~112개, P5 74~79개. 구간은 cold 집합을 고정한 조건부 구간이고 P5 cold 집합은 모든 시드에서 같다",
         "- Mult-VAE의 coldonly R@10은 학습되지 않은 출력층의 순서라 무작위 수준으로 본다", ""]
    s.append(table("P1", ["overall", "tail"], WARM, KW, "P1 보고서 분할"))
    s.append(table("P2", ["overall", "tail"], WARM, KW, "P2 URL 묶음 분할"))
    s.append(route_w())
    s.append(table("P4", ["cold"], COLD, KC, "P4 무작위 층화 10% cold, cold 기준"))
    s.append(table("P6", ["cold"], COLD, KC, "P6 빈도 맞춤 무작위 cold, cold 기준"))
    s.append(table("P5", ["cold", "cold_p6"], COLD, KC, "P5 2022년 이후 새 기법 cold"))
    s.append(table("P5", ["overall"], COLD, KC, "P5 overall 기준 (cold 신호 없이 고른 경우)"))
    s.append(families())
    s.append(kd4())
    s.append(kd5())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(s))
    print(OUT)
