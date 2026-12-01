"""Render an aggregate CSV (src/eval/aggregate.py) as a markdown table for a factsheet.
Numbers are copied from the CSV only (no recomputation).

usage. bin/py src/eval/factsheet_table.py results/tables/E1_P0_tie.csv
"""
import csv
import sys


def f3(x):
    return f"{float(x):.3f}"


def ci(r, m):
    return f"{f3(r[m])} [{f3(r[m + '_lo'])}, {f3(r[m + '_hi'])}]"


def p(x):
    return "<0.001" if float(x) < 0.001 else f3(x)


def render(path):
    rows = list(csv.DictReader(open(path)))
    has_ref = any(r.get("d_R@20") for r in rows)
    head = ["모델", "기준", "R@10", "R@20 [95% CI]", "R@50", "NDCG@20",
            "희소 R@20 (빈도<20) [95% CI]", "희소 R@20 (빈도<5)", "Cov@20", "AvgPop@20"]
    if has_ref:
        head += ["R@20 차이 [95% CI]", "Holm p", "희소 차이 [95% CI]", "Holm p "]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["model"], r["criterion"], f3(r["R@10"]), ci(r, "R@20"), f3(r["R@50"]),
                 f3(r["NDCG@20"]), ci(r, "tailR@20<20"), f3(r["tailR@20<5"]),
                 f3(r["Cov@20"]), f"{float(r['AvgPop@20']):.1f}"]
        if has_ref:
            if r.get("d_R@20"):
                cells += [f"{float(r['d_R@20']):+.3f} [{f3(r['d_R@20_lo'])}, {f3(r['d_R@20_hi'])}]",
                          p(r["pholm_R@20"]),
                          f"{float(r['d_tailR@20<20']):+.3f} [{f3(r['d_tailR@20<20_lo'])}, {f3(r['d_tailR@20<20_hi'])}]",
                          p(r["pholm_tailR@20<20"])]
            else:
                cells += ["기준 모델", "", "", ""]
        out.append("| " + " | ".join(cells) + " |")
    n = rows[0]["n_reports_per_seed"]
    out.append("")
    out.append(f"시드당 평가 보고서 {n}개, 평가 방식 {rows[0]['mode']}, 원본 `{path}`")
    return "\n".join(out)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(render(path))
        print()
