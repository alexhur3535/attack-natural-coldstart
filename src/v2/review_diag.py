"""v2c C. Descriptive diagnostics for the external review (2026-12-01, post hoc) and the v2c factsheet.

diag()       structure only, no model and no test fold.
             (1) ties at the top-50 cut of each raw relation (how often the frozen argsort cut picks among tied
                 entries, and whether the kept tied entries sit late in the column order, which follows ATT&CK ID
                 and so technique age)
             (2) tactic profile of the cold sets (P5 fixed, P6 per test seed). distinct tactic sets, share of the
                 most common tactic, share of cold pairs with an identical tactic set
             (3) KD5 tactic values already on disk (results/v2/test_attrib), single relation, leave one out, Shapley
factsheet()  numbers of A (alpharec_fullneg), B (review_sens) and C in results/v2/factsheets/review_v2c.md

usage. bin/py src/v2/review_diag.py diag | factsheet
"""
from __future__ import annotations

import glob
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval import common as C  # noqa: E402
from src.v2 import dev as D  # noqa: E402
from src.v2 import protocols_v2 as P2  # noqa: E402

DIAG = ROOT / "results" / "v2" / "review_diag.json"
FS = ROOT / "results" / "v2" / "factsheets" / "review_v2c.md"
SEEDS = (20, 21, 22, 23, 24)


def ties_at_cut(K, k=50):
    n = len(K)
    rows_over, rows_tie, kept_pos, drop_pos, grp = 0, 0, [], [], []
    for i in range(n):
        r = K[i]
        if (r > 0).sum() <= k:
            continue
        rows_over += 1
        order = np.argsort(r)
        kept = set(order[-k:].tolist())
        cut = r[order[-k]]
        tied = np.flatnonzero(r == cut)
        if len(tied) > 1 and any(t not in kept for t in tied):
            rows_tie += 1
            grp.append(len(tied))
            for t in tied:
                (kept_pos if t in kept else drop_pos).append(t / (n - 1))
    return {"rows_over_k": rows_over, "rows_cut_inside_tie": rows_tie,
            "mean_tie_group": float(np.mean(grp)) if grp else 0.0,
            "kept_tied_mean_col_pos": float(np.mean(kept_pos)) if kept_pos else None,
            "dropped_tied_mean_col_pos": float(np.mean(drop_pos)) if drop_pos else None}


def tactic_profile(techs, att, cold):
    sets = [frozenset(att.tactics(techs[j])) for j in np.flatnonzero(cold)]
    cnt = Counter(t for s in sets for t in s)
    top, topn = cnt.most_common(1)[0]
    pairs = list(itertools.combinations(range(len(sets)), 2))
    same = sum(sets[a] == sets[b] for a, b in pairs) / len(pairs)
    return {"n": len(sets), "distinct_sets": len(set(sets)), "top_tactic": top, "top_share": topn / len(sets),
            "identical_pair_share": same, "tactic_counts": dict(cnt.most_common())}


def diag():
    ds, att = C.data(), C.attack()
    from src.v2 import review_sens as RS
    raw = RS.raw_mats()
    out = {"ties_at_top50": {r: ties_at_cut(raw[r]) for r in D.RELS}}
    allm = np.ones(len(ds.techs), bool)
    out["tactic_all"] = tactic_profile(ds.techs, att, allm)
    out["tactic_P5"] = tactic_profile(ds.techs, att, P2.new_mask(ds.techs))
    p6 = [tactic_profile(ds.techs, att, D.split("P6", s).meta["cold"]) for s in SEEDS]
    out["tactic_P6"] = {k: float(np.mean([x[k] for x in p6])) for k in ("n", "distinct_sets", "top_share",
                                                                         "identical_pair_share")}
    out["tactic_P6"]["top_tactics"] = [x["top_tactic"] for x in p6]
    # (4) alignment of each raw relation with co-occurrence for the cold techniques (all 6,269 reports, as KD1).
    # For cold j, warm i (not in the cold set) is positive if some report contains both. AUC of K[j, i].
    from sklearn.metrics import roc_auc_score
    Xb = (ds.X > 0).astype(np.float64)
    CO = (Xb.T @ Xb) > 0

    def align(cold):
        warm = np.flatnonzero(~cold)
        res = {}
        for r in D.RELS:
            aucs = []
            for j in np.flatnonzero(cold):
                y = CO[j, warm]
                if 0 < y.sum() < len(y):
                    aucs.append(roc_auc_score(y, raw[r][j, warm]))
            res[r] = {"auc": float(np.mean(aucs)), "n": len(aucs)}
        return res
    out["cooc_auc_P5"] = align(P2.new_mask(ds.techs))
    a6 = [align(D.split("P6", s).meta["cold"]) for s in SEEDS]
    out["cooc_auc_P6"] = {r: {"auc": float(np.mean([x[r]["auc"] for x in a6])),
                              "n": float(np.mean([x[r]["n"] for x in a6]))} for r in D.RELS}
    kd5 = {}
    for p in ("P6", "P5"):
        acc = defaultdict(list)
        for f in sorted(glob.glob(str(ROOT / "results/v2/test_attrib" / f"{p}_seed*_*_cold.json"))):
            o = json.loads(Path(f).read_text())
            for key in ("single", "loro", "shapley"):
                acc[key].append(o[key]["coldonly_R@10"]["tac"])
        kd5[p] = {k: {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v)), "n": len(v)}
                  for k, v in acc.items()}
    out["kd5_tactic_coldonly"] = kd5
    C.jdump(out, DIAG)
    print(json.dumps(out, indent=1))


def _mean_sd(xs):
    xs = [x for x in xs if x == x]
    return (float(np.mean(xs)), float(np.std(xs))) if xs else (float("nan"), float("nan"))


def part_a():
    from src.eval import stats as ST
    from src.v2 import aggregate_v2 as AG
    spec = json.loads((ROOT / "results/v2/freeze_v2c.json").read_text())["A_alpharec_fullneg"]["family_F6"]
    L = ["## A. AlphaRec-style 전체 카탈로그 negative (사후, freeze_v2c)", "",
         "- 값은 시드 20~24 평균, 괄호는 시드 층화 보고서 부트스트랩 95% 구간, cold 기준 선택",
         "- 무작위 수준 cold-only R@10 P4 0.169, P6와 P5 0.127", "",
         "| 프로토콜 | 모델 | mixed cold R@20 | cold-only R@10 | 선택 (tau, epochs) |", "|---|---|---|---|---|"]
    for p in ("P4", "P6", "P5"):
        for m in ("alpharec", "alpharec_fullneg"):
            cells = []
            for k in ("cold_R@20", "coldonly_R@10"):
                ps = AG.per_seed(p, m, "cold", k)
                if ps is None:
                    cells.append("")
                    continue
                e, lo, hi = ST.bootstrap_ci([a for a, _ in ps])
                cells.append(f"{e:.3f} [{lo:.3f}, {hi:.3f}]")
            sels = []
            for s in SEEDS:
                f = ROOT / "results/v2/test" / p / f"seed{s}" / f"{m}.json"
                if f.exists():
                    h = json.loads(f.read_text())["selected"].get("cold", {})
                    sels.append(f"{h.get('tau')}/{h.get('epochs')}")
            L.append(f"| {p} | {m} | " + " | ".join(cells) + " | " + " ".join(sels) + " |")
    L += ["", "### F6 짝 비교 (a 빼기 b, 군과 지표 안 Holm)", "",
          "| 지표 | 프로토콜 | diff | 95% 구간 | p | Holm p |", "|---|---|---|---|---|---|"]
    for key in spec["metrics"]:
        block = []
        for p in spec["protocols"]:
            r = AG.paired(p, "alpharec_fullneg", "cold", "alpharec", "cold", key)
            if r:
                block.append((p, r))
        adj = ST.holm([r[3] for _, r in block]) if block else []
        for (p, r), q in zip(block, adj):
            L.append(f"| {key} | {p} | {r[0]:+.4f} | [{r[1]:+.4f}, {r[2]:+.4f}] | {r[3]:.4f} | {q:.4f} |")
    return "\n".join(L) + "\n"


def part_b():
    from src.v2 import review_sens as RS
    base = ROOT / "results/v2/review_sens/test"
    L = ["## B. 관계 행렬 구성 민감도 (사후, freeze_v2c, 검증 선택 고정, 시드 20~24 평균)", "",
         "- k50은 동결 구성을 다시 계산한 값으로 KD5 저장값과 일치해야 한다",
         "- 괄호 안은 시드 사이 표준편차", ""]
    chk = []
    for f in sorted(base.glob("k50/P[65]_seed*_cold.json")):
        o = json.loads(f.read_text())
        g = ROOT / "results/v2/test_attrib" / f.name
        if g.exists():
            chk.append(abs(o["v_all"]["coldonly_R@10"] - json.loads(g.read_text())["v_all"]["coldonly_R@10"]))
    L.append(f"- k50 대 KD5 저장값 cold-only R@10 최대 차이 {max(chk) if chk else float('nan'):.2e} ({len(chk)}개 파일)")
    L += ["", "| 변형 | 모델 | P1 R@20 overall | P1 rare R@20 tail | P4 cold-only | P6 cold-only | P5 cold-only | "
          "P5/P6 비율 |", "|---|---|---|---|---|---|---|---|"]

    def v(var, p, m, c, k):
        return [json.loads(f.read_text())["v_all"][k] for f in sorted(base.glob(f"{var}/{p}_seed*_{m}_{c}.json"))]
    for var in RS.VARIANTS:
        for m in ("kplae_uni", "rp3b_kall"):
            r1, t1 = v(var, "P1", m, "overall", "R@20"), v(var, "P1", m, "tail", "tailR@20<20")
            c4, c6, c5 = (v(var, p, m, "cold", "coldonly_R@10") for p in ("P4", "P6", "P5"))
            cells = [f"{_mean_sd(x)[0]:.3f} ({_mean_sd(x)[1]:.3f}) n={len(x)}" for x in (r1, t1, c4, c6, c5)]
            ratio = _mean_sd(c5)[0] / _mean_sd(c6)[0] if c6 and c5 else float("nan")
            L.append(f"| {var} | {m} | " + " | ".join(cells) + f" | {ratio:.2f} |")
    L += ["", "### P6, P5 cold-only R@10 Shapley (두 모델, 다섯 시드, 10개 평균, 괄호는 최소와 최대)", "",
          "| 변형 | 프로토콜 | " + " | ".join(D.RELS) + " | 최대 관계 |", "|---" * (len(D.RELS) + 3) + "|"]
    for var in RS.VARIANTS:
        for p in ("P6", "P5"):
            fs = sorted(base.glob(f"{var}/{p}_seed*_cold.json"))
            if not fs:
                continue
            sh = {r: [json.loads(f.read_text())["shapley"]["coldonly_R@10"][r] for f in fs] for r in D.RELS}
            mean = {r: float(np.mean(sh[r])) for r in D.RELS}
            top = max(mean, key=mean.get)
            L.append(f"| {var} | {p} | " + " | ".join(f"{mean[r]:+.3f} ({min(sh[r]):+.3f}, {max(sh[r]):+.3f})"
                                                    for r in D.RELS) + f" | {top} n={len(fs)} |")
    L += ["", "### 단일 관계 이득 (해당 관계만 쓴 cold-only R@10 빼기 지식 없음, 10개 평균)", "",
          "| 변형 | 프로토콜 | " + " | ".join(D.RELS) + " |", "|---" * (len(D.RELS) + 2) + "|"]
    for var in RS.VARIANTS:
        for p in ("P6", "P5"):
            fs = sorted(base.glob(f"{var}/{p}_seed*_cold.json"))
            if fs:
                L.append(f"| {var} | {p} | " + " | ".join(
                    f"{np.mean([json.loads(f.read_text())['single']['coldonly_R@10'][r] for f in fs]):+.3f}"
                    for r in D.RELS) + " |")
    return "\n".join(L) + "\n"


def part_c():
    o = json.loads(DIAG.read_text())
    L = ["## C. 구조 진단 (모델 학습 없음)", "", "### 상위 50 자르기에서 동점", "",
         "- 열 위치는 0이 첫 열, 1이 마지막 열 (열 순서는 ATT&CK ID 순서)", "",
         "| 관계 | 양수 50개 초과 행 | 동점 안에서 잘린 행 | 잘린 자리 평균 동점 크기 | 남은 동점 평균 열 위치 | "
         "버린 동점 평균 열 위치 |", "|---|---|---|---|---|---|"]
    for r, t in o["ties_at_top50"].items():
        f = (lambda x: "" if x is None else f"{x:.3f}")
        L.append(f"| {r} | {t['rows_over_k']} | {t['rows_cut_inside_tie']} | {t['mean_tie_group']:.1f} | "
                 f"{f(t['kept_tied_mean_col_pos'])} | {f(t['dropped_tied_mean_col_pos'])} |")
    a, p5, p6 = o["tactic_all"], o["tactic_P5"], o["tactic_P6"]
    L += ["", "### cold 집합의 tactic 구성", "", "| 집합 | 기법 수 | 서로 다른 tactic 집합 | 최다 tactic 비율 | "
          "tactic 집합이 같은 쌍 비율 |", "|---|---|---|---|---|",
          f"| 전체 기법 | {a['n']} | {a['distinct_sets']} | {a['top_share']:.3f} ({a['top_tactic']}) | "
          f"{a['identical_pair_share']:.3f} |",
          f"| P5 | {p5['n']} | {p5['distinct_sets']} | {p5['top_share']:.3f} ({p5['top_tactic']}) | "
          f"{p5['identical_pair_share']:.3f} |",
          f"| P6 (시드 평균) | {p6['n']:.0f} | {p6['distinct_sets']:.1f} | {p6['top_share']:.3f} | "
          f"{p6['identical_pair_share']:.3f} |", "",
          "### KD5 tactic 값 (cold-only R@10, 동결 구성, 두 모델과 다섯 시드 10개)", "",
          "| 프로토콜 | 단일 관계 이득 | 하나 빼기 (전체 빼기 tactic 없는 전체) | Shapley |", "|---|---|---|---|"]
    for p in ("P6", "P5"):
        k = o["kd5_tactic_coldonly"][p]
        L.append(f"| {p} | " + " | ".join(f"{k[x]['mean']:+.3f} [{k[x]['min']:+.3f}, {k[x]['max']:+.3f}]"
                                          for x in ("single", "loro", "shapley")) + " |")
    return "\n".join(L) + "\n"


def factsheet():
    s = ["# v2c 리뷰 대응 사후 점검 factsheet (2026-12-01)", "",
         "- 자동 외부 리뷰의 지적에 맞춰 추가한 점검이다. 동결된 v2, v2b 결과를 모두 본 뒤에 설계했고, "
         "시험 시드 실행 전에 freeze_v2c로 등록했다 (results/v2/freeze_v2c.json, 예측 포함)",
         "- 숫자는 `src/v2/review_diag.py factsheet`가 results/v2 아래 파일에서 뽑았다", "",
         part_a(), part_b(), part_c()]
    FS.write_text("\n".join(s))
    print(FS)


if __name__ == "__main__":
    {"diag": diag, "factsheet": factsheet}[sys.argv[1]]()
