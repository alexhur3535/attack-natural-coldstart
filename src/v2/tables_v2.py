"""v2 LaTeX tables from the test seeds 20-24 (booktabs, LNCS width). Numbers only, captions are short labels.

  T1_v2_protocols  cold sets of P4, P6, P5 (KD4 and the test folds)
  T2_v2_warm       P1 and P2, overall criterion (neural rows with a dagger are the post hoc freeze_v2b additions)
  T3_v2_cold       P4, P6, P5, cold criterion (mixed cold R@20 and cold-only R@10)
  T4_v2_relations  relation profile (KD1 alignment, KD5 Shapley, KD6 post hoc neighbourhood and coverage proxy)

usage. bin/py src/v2/tables_v2.py  -> results/v2/tables/T*_v2_*.tex
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
T = ROOT / "results" / "v2" / "tables"
KD = ROOT / "results" / "v2" / "kd"
RUNS = ROOT / "results" / "v2" / "runs"
ATTR = ROOT / "results" / "v2" / "test_attrib"
SEEDS = (20, 21, 22, 23, 24)
NAMES = {"pop": "Popularity", "iknn": "ItemKNN", "ease": "EASE", "edlae": "EDLAE", "ease_dan": "EASE + DAN",
         "marec": "MARec-style", "l3ae_tfidf": "L3AE-style (TF-IDF)", "l3ae_bge": "L3AE-style (bge-m3)",
         "krease_th": "KR-EASE", "kplae_uni": "KP-LAE (uniform)", "kplae_nnls": "KP-LAE (NNLS)",
         "rp3b": "RP3$\\beta$", "rp3b_kall": "RP3$\\beta$-K", "multvae": "Mult-VAE", "route": "Route",
         "hier_rule": "Hierarchy rule", "content_th": "Content (desc.+hier.)", "content_nnls": "Content (NNLS)",
         "krease_th+cal": "KR-EASE +cal", "kplae_uni+cal": "KP-LAE +cal", "rp3b_kall+cal": "RP3$\\beta$-K +cal",
         "krease_th+prop": "KR-EASE +prop", "kplae_uni+prop": "KP-LAE +prop",
         "rp3b_kall+prop": "RP3$\\beta$-K +prop",
         "lightgcn": "LightGCN$^\\dagger$", "flowcf": "FlowCF$^\\dagger$", "multvae_pia": "Mult-VAE + PIA$^\\dagger$",
         "alpharec": "AlphaRec-style$^\\dagger$"}
NEURAL = ["lightgcn", "flowcf", "multvae_pia", "alpharec"]     # post hoc additions (freeze_v2b), marked with a dagger


def rows(proto):
    return {(r["model"], r["criterion"]): r for r in csv.DictReader(open(T / f"main_{proto}.csv"))}


def f3(x):
    return f"{float(x):.3f}" if x not in ("", None) else "--"


def bold_best(table, cols, skip=()):
    """Bold the column maximum (ties included) over rows not in skip."""
    for c in cols:
        vals = [float(r[c]) for r in table if r["key"] not in skip and r.get(c) not in ("", None)]
        if not vals:
            continue
        best = max(vals)
        for r in table:
            if r["key"] not in skip and r.get(c) not in ("", None) and abs(float(r[c]) - best) < 5e-4:
                r[c + "_b"] = True


def cellv(r, c):
    s = f3(r.get(c, ""))
    return f"\\textbf{{{s}}}" if r.get(c + "_b") else s


def write(name, lines):
    (T / name).write_text("\n".join(lines) + "\n")
    print("wrote", T / name)


def halfwidth(proto, crit, models, key):
    R = rows(proto)
    return max(max(float(R[(m, crit)][key]) - float(R[(m, crit)][key + "_lo"]),
                   float(R[(m, crit)][key + "_hi"]) - float(R[(m, crit)][key])) for m in models)


def t1():
    kd4 = list(csv.DictReader(open(KD / "kd4_seeds20_21_22_23_24.csv")))
    L = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
         "Protocol & Cold & Mean freq. & Test reports & Target & Prior mass & Random \\\\",
         " & techn. & (all data) & w/ cold target & share & from cold & cold-only R@10 \\\\", "\\midrule"]
    lab = {"P4": "P4 random", "P6": "P6 freq.-matched", "P5": "P5 new (2022+)"}
    for p in ("P4", "P6", "P5"):
        q = [r for r in kd4 if r["protocol"] == p]
        nrep = [len(np.load(RUNS / p / f"seed{s}" / "kplae_uni__cold.npz")["cold_rows"]) for s in SEEDS]
        nc = int(q[0]["n_cold"])
        rnd = float(rows(p)[("rp3b", "cold")]["coldonly_R@10"])   # all cold scores tied, the exact random level
        L.append(f"{lab[p]} & {nc} & {np.mean([float(r['mean_full_freq']) for r in q]):.1f} & "
                 f"{min(nrep)}--{max(nrep)} & {np.mean([float(r['target_share']) for r in q]):.3f} & "
                 f"{np.mean([float(r['prior_mass_from_cold_uni']) for r in q]):.3f} & {rnd:.3f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("T1_v2_protocols.tex", L)


def t2():
    groups = [["pop", "iknn", "rp3b"], ["ease", "edlae", "ease_dan"],
              ["marec", "l3ae_tfidf", "l3ae_bge", "krease_th", "kplae_uni", "kplae_nnls"],
              ["rp3b_kall", "multvae", "route"], NEURAL, ["hier_rule", "content_nnls"]]
    P1, P2 = rows("P1"), rows("P2")
    tab = []
    for g in groups:
        for m in g:
            a, b = P1[(m, "overall")], P2[(m, "overall")]
            tab.append({"key": m, "p1r": a["R@20"], "p1n": a["NDCG@20"], "p1t": a["tailR@20<20"],
                        "p1c": a["Cov@20"], "p2r": b["R@20"], "p2t": b["tailR@20<20"], "grp": len(tab) == 0})
    bold_best(tab, ["p1r", "p1n", "p1t", "p2r", "p2t"], skip=("hier_rule", "content_nnls"))
    L = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
         " & \\multicolumn{4}{c}{P1 held-out reports} & \\multicolumn{2}{c}{P2 URL-grouped} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}",
         "Model & R@20 & NDCG@20 & Rare R@20 & Cov@20 & R@20 & Rare R@20 \\\\", "\\midrule"]
    i = 0
    for g in groups:
        for m in g:
            r = tab[i]
            i += 1
            L.append(f"{NAMES[m]} & {cellv(r, 'p1r')} & {cellv(r, 'p1n')} & {cellv(r, 'p1t')} & {f3(r['p1c'])} & "
                     f"{cellv(r, 'p2r')} & {cellv(r, 'p2t')} \\\\")
        if g is not groups[-1]:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("T2_v2_warm.tex", L)
    allm = [m for g in groups[:-1] for m in g if m != "pop"]
    return {"R@20": round(max(halfwidth(p, "overall", allm, "R@20") for p in ("P1", "P2")), 3),
            "rare": round(max(halfwidth(p, "overall", allm, "tailR@20<20") for p in ("P1", "P2")), 3)}


def t3():
    # the knowledge-free neural additions (lightgcn, flowcf, multvae_pia) only show the arbitrary order of untrained
    # cold columns, so Table 3 keeps alpharec only (cut for the 12-page draft, 2026-11-30, values in the factsheet)
    groups = [["rp3b", "multvae"], ["alpharec"], ["marec", "l3ae_bge", "krease_th", "kplae_uni", "rp3b_kall", "route"],
              ["krease_th+cal", "kplae_uni+cal", "rp3b_kall+cal"], ["krease_th+prop", "kplae_uni+prop", "rp3b_kall+prop"],
              ["hier_rule", "content_nnls"]]
    R = {p: rows(p) for p in ("P4", "P6", "P5")}
    tab = []
    for g in groups:
        for m in g:
            d = {"key": m}
            for p in ("P4", "P6", "P5"):
                r = R[p][(m, "cold")]
                d[p + "c"], d[p + "o"] = r["cold_R@20"], r["coldonly_R@10"]
            tab.append(d)
    bold_best(tab, ["P4c", "P4o", "P6c", "P6o", "P5c", "P5o"], skip=("hier_rule", "content_nnls"))
    L = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
         " & \\multicolumn{2}{c}{P4 random} & \\multicolumn{2}{c}{P6 freq.-matched} & \\multicolumn{2}{c}{P5 new} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
         "Model & mixed & cold-only & mixed & cold-only & mixed & cold-only \\\\", "\\midrule"]
    i = 0
    for g in groups:
        for m in g:
            r = tab[i]
            i += 1
            L.append(f"{NAMES[m]} & " + " & ".join(cellv(r, p + s) for p in ("P4", "P6", "P5") for s in ("c", "o"))
                     + " \\\\")
        if g is not groups[-1]:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("T3_v2_cold.tex", L)
    ms = [m for g in groups for m in g if m not in ("rp3b",)]
    return {p: round(halfwidth(p, "cold", ms, "coldonly_R@10"), 3) for p in ("P4", "P6", "P5")}


def t4():
    kd1 = {r["relation"].replace("10", ""): r for r in csv.DictReader(open(KD / "kd1.csv"))}
    kd6 = {(r["protocol"], r["relation"]): r for r in csv.DictReader(open(KD / "kd6_posthoc_vs_kd5.csv"))}
    kd6c = {(r["protocol"], r["relation"]): r for r in csv.DictReader(open(KD / "kd6c_posthoc_summary.csv"))}
    sh = {}
    for f in ATTR.glob("*.json"):
        o = json.loads(f.read_text())
        key = ("P1rare", None) if (o["protocol"] == "P1" and o["criterion"] == "overall") else \
            ((o["protocol"] + "cold", None) if o["criterion"] == "cold" and o["protocol"] in ("P6", "P5") else None)
        if key is None:
            continue
        m = "tailR@20<20" if key[0] == "P1rare" else "coldonly_R@10"
        for r, v in o["shapley"][m].items():
            sh.setdefault((key[0], r), []).append(v)
    rels = [("txt", "Description (TF-IDF)"), ("emb", "Description (bge-m3)"), ("hier", "Hierarchy"),
            ("tac", "Tactic"), ("dc", "Data component"), ("mit", "Mitigation")]
    L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
         " & KD1 & \\multicolumn{3}{c}{KD5 Shapley} & \\multicolumn{2}{c}{KD6 from cold} & KD6 \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}",
         "Relation & AUC & P1 rare & P6 cold & P5 cold & P6 & P5 & coverage \\\\", "\\midrule"]
    for r, lab in rels:
        a = kd1[r]["auc_ease"] if r in kd1 else ""
        # coverage-only ranker minus the all-tied ranker (txt covers every cold technique, so its proxy is random)
        cov = float(kd6c[("P5", r)]["proxy_coldonly_R10"]) - float(kd6c[("P5", "txt")]["proxy_coldonly_R10"])
        L.append(f"{lab} & {f3(a)} & {np.mean(sh[('P1rare', r)]):+.3f} & {np.mean(sh[('P6cold', r)]):+.3f} & "
                 f"{np.mean(sh[('P5cold', r)]):+.3f} & {float(kd6[('P6', r)]['from_cold']):.3f} & "
                 f"{float(kd6[('P5', r)]['from_cold']):.3f} & {cov:+.3f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("T4_v2_relations.tex", L)


if __name__ == "__main__":
    t1()
    hw2 = t2()
    hw3 = t3()
    t4()
    json.dump({"T2_max_ci_halfwidth": hw2, "T3_max_coldonly_ci_halfwidth": hw3},
              open(T / "T_v2_ci_halfwidths.json", "w"), indent=1)
    print(hw2, hw3)
