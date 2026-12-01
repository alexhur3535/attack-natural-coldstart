"""E7 (P3 tactic order). Writes results/tables/E7_P3_prior_flow.json and E7_P3_split.csv, then
results/factsheets/E7_P3.md. No model is fitted and no test score is computed here.

- prior flow. Row mass of the th prior P from early-tactic techniques (observed side of P3) that
  lands on later-tactic techniques (hidden side), against the share of later-tactic techniques.
  Uses only ATT&CK content, no data split.
- split. Per seed counts of P3 evaluation reports and their observed and hidden technique counts,
  and how many hidden targets are rare (frequency in train plus validation below 20), as in
  src/eval/split_stats.py.
- result tables are copied from results/tables/E2_P3.csv (ref EASE) and E2_P3_reflgcn.csv
  (ref LightGCN), and the selected hyperparameters from configs/selected/P3.

usage. bin/py src/eval/e7_p3.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C, protocols as P  # noqa: E402

T, F = C.ROOT / "results" / "tables", C.ROOT / "results" / "factsheets"
LABEL = {"krease_th": "KR-EASE", "lightgcn": "LightGCN", "multvae": "Mult-VAE", "ease": "EASE", "bpr": "BPR",
         "ease_pop": "EASE + pop", "iknn": "ItemKNN", "wmf": "WMF", "pop": "Pop", "tie_wals": "TIE WALS"}


def prior_flow():
    early = C.early()
    Pm = np.asarray(C.priors(None, ("th",))["th"], dtype=float)
    late = ~early
    e_mass = Pm[early].sum()
    l_mass = Pm[late].sum()
    out = {"n_techniques": int(len(early)), "n_early": int(early.sum()), "n_later": int(late.sum()),
           "early_tactics": list(P.EARLY_TACTICS),
           "later_share_of_techniques": float(late.mean()),
           "early_rows_mass_to_later": float(Pm[np.ix_(early, late)].sum() / e_mass),
           "early_rows_mass_to_early": float(Pm[np.ix_(early, early)].sum() / e_mass),
           "later_rows_mass_to_later": float(Pm[np.ix_(late, late)].sum() / l_mass),
           "early_rows_with_no_later_link": int((Pm[np.ix_(early, late)].sum(1) == 0).sum()),
           "prior": "th (txt 1, hier 1)", "diag_zero": bool(np.allclose(np.diag(Pm), 0))}
    (T / "E7_P3_prior_flow.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def split_stats():
    ds, early = C.data(), C.early()
    rows = []
    for seed in C.TEST_SEEDS:
        s = C.split("P3", seed)
        rare = s.Xfit.sum(0) < 20
        for part, fold in (("val", s.val), ("test", s.test)):
            th = fold.hid[:, rare].sum(1)
            rows.append(dict(seed=seed, part=part, n_reports=len(fold.rows),
                             mean_observed=float(fold.obs.sum(1).mean()), mean_hidden=float(fold.hid.sum(1).mean()),
                             hidden_targets=int(fold.hid.sum()), rare_hidden_targets=int(th.sum()),
                             reports_with_rare_target=int((th > 0).sum())))
    rows.append(dict(seed="all", part="data", n_reports=int(len(ds.X)),
                     mean_observed=float((ds.X * early[None, :]).sum(1).mean()),
                     mean_hidden=float((ds.X * (~early)[None, :]).sum(1).mean()),
                     hidden_targets="", rare_hidden_targets="", reports_with_rare_target=""))
    with open(T / "E7_P3_split.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def ci(r, k):
    return f"{float(r[k]):.3f} [{float(r[k + '_lo']):.3f}, {float(r[k + '_hi']):.3f}]"


def delta(r, k):
    if not r.get("d_" + k):
        return "기준"
    return (f"{float(r['d_' + k]):+.3f} [{float(r['d_' + k + '_lo']):+.3f}, {float(r['d_' + k + '_hi']):+.3f}], "
            f"Holm p {float(r['pholm_' + k]):.3f}")


def factsheet(flow, srows):
    ref_e = list(csv.DictReader(open(T / "E2_P3.csv")))
    ref_l = {(r["model"], r["criterion"]): r for r in csv.DictReader(open(T / "E2_P3_reflgcn.csv"))}
    out = ["# E7 P3 전술 순서 프로토콜", "",
           "- 시드 5~9, 보고서 분할 72/8/20, 관측 기법을 순위에서 빼는 평가(excl)",
           f"- 관측은 가장 이른 전술이 {', '.join(flow['early_tactics'])} 중 하나인 기법, 숨김은 나머지 기법",
           "- 희소는 학습과 검증 보고서 합친 빈도 20 미만",
           "- 신뢰구간과 차이는 시드별 테스트 보고서 재표집 bootstrap 1,000회, Holm 보정은 표 안에서",
           "- 원본 `results/tables/E2_P3.csv` (기준 EASE), `results/tables/E2_P3_reflgcn.csv` (기준 LightGCN), "
           "`results/tables/E7_P3_prior_flow.json`, `results/tables/E7_P3_split.csv`",
           "- 생성 스크립트 `src/eval/e7_p3.py`", "",
           "## 표 1. 기법 구성과 사전 정보 흐름 (분할과 무관, 테스트 점수 없음)", "", "| 항목 | 값 |", "|---|---|",
           f"| 전체 기법 수 | {flow['n_techniques']} |",
           f"| 관측 쪽(이른 전술) 기법 수 | {flow['n_early']} |",
           f"| 숨김 쪽(나중 전술) 기법 수 | {flow['n_later']} |",
           f"| 나중 전술 기법 비율 | {flow['later_share_of_techniques']:.3f} |",
           f"| 이른 전술 행의 사전 정보 질량 중 나중 전술 열로 가는 비율 | {flow['early_rows_mass_to_later']:.3f} |",
           f"| 이른 전술 행의 사전 정보 질량 중 이른 전술 열에 남는 비율 | {flow['early_rows_mass_to_early']:.3f} |",
           f"| 나중 전술 행의 사전 정보 질량 중 나중 전술 열에 남는 비율 | {flow['later_rows_mass_to_later']:.3f} |",
           f"| 나중 전술 열로 가는 연결이 하나도 없는 이른 전술 행 수 | {flow['early_rows_with_no_later_link']} |", "",
           "## 표 2. P3 평가 보고서 구성", "",
           "| 시드 | 구분 | 평가 보고서 | 관측 기법 평균 | 숨긴 기법 평균 | 숨긴 정답 수 | 희소 숨긴 정답 수 | 희소 정답 보유 보고서 |",
           "|---|---|---|---|---|---|---|---|"]
    for r in srows:
        if r["part"] == "data":
            continue
        out.append(f"| {r['seed']} | {r['part']} | {r['n_reports']} | {r['mean_observed']:.2f} | {r['mean_hidden']:.2f} | "
                   f"{r['hidden_targets']} | {r['rare_hidden_targets']} | {r['reports_with_rare_target']} |")
    d = srows[-1]
    out += ["", f"전체 {d['n_reports']}개 보고서 기준 보고서당 이른 전술 기법 평균 {d['mean_observed']:.2f}, "
            f"나중 전술 기법 평균 {d['mean_hidden']:.2f} (평가 보고서 선별 전)", "",
            "## 표 3. P3 테스트 R@20과 희소 R@20 [95% CI]", "",
            "| 모델 | 기준 | R@20 | 희소 R@20 | EASE 대비 R@20 차이 | EASE 대비 희소 R@20 차이 | LightGCN 대비 R@20 차이 | LightGCN 대비 희소 R@20 차이 |",
            "|---|---|---|---|---|---|---|---|"]
    for r in ref_e:
        lg = ref_l.get((r["model"], r["criterion"]), {})
        out.append(f"| {LABEL.get(r['model'], r['model'])} | {r['criterion']} | {ci(r, 'R@20')} | {ci(r, 'tailR@20<20')} | "
                   f"{delta(r, 'R@20')} | {delta(r, 'tailR@20<20')} | "
                   f"{delta(lg, 'R@20') if lg else ''} | {delta(lg, 'tailR@20<20') if lg else ''} |")
    out += ["", f"시드당 평가 보고서 {ref_e[0]['n_reports_per_seed']}개", "",
            "## 표 4. P3 선택된 하이퍼파라미터 (기준 overall)", "", "| 모델 | 시드 5 | 시드 6 | 시드 7 | 시드 8 | 시드 9 |",
            "|---|---|---|---|---|---|"]
    for m in ("krease_th", "ease", "lightgcn", "multvae", "bpr", "wmf"):   # iknn has no hyperparameter
        cells = []
        for s in C.TEST_SEEDS:
            p = C.SELECTED / "P3" / f"seed{s}" / f"{m}.json"
            hp = json.loads(p.read_text())["selected"]["overall"] if p.exists() else None
            cells.append(" ".join(f"{k} {v:g}" if isinstance(v, (int, float)) else f"{k} {v}" for k, v in hp.items())
                         if hp else "")
        out.append(f"| {LABEL.get(m, m)} | " + " | ".join(cells) + " |")
    out += ["", "## 격자 끝 기록 (audit log에서 옮김)", "",
            "- KR-EASE와 EASE는 5개 시드 모두 lam 1000 (격자 위 끝) 선택. KR-EASE 격자는 인수인계 5절로 고정, EASE 차이 최대 0.016으로 기준 0.02 미만",
            "- WMF는 테스트 전 k 4 (아래 끝) 5개 시드, 차이 최대 0.040으로 격자를 k 2, 4, 8, 16, 32로 이동",
            "- 이동 뒤 k 2 (새 아래 끝) 5개 시드, 차이 최대 0.064. 이 점검은 테스트 뒤에 이루어짐 (절차 실수로 기록). WMF P3 희소 R@20은 모든 시드 0.000",
            "- Mult-VAE epochs 1600 3개 시드 차이 최대 0.023, Mult-VAE 격자 이동 상한으로 그대로 둠", ""]
    path = F / "E7_P3.md"
    path.write_text("\n".join(out) + "\n")
    bad = [i + 1 for i, line in enumerate(path.read_text().splitlines()) if ":" in line or ";" in line]
    if bad:
        sys.exit(f"forbidden punctuation in {path} lines {bad}")
    print("wrote", path)


flow = prior_flow()
print(json.dumps(flow))
factsheet(flow, split_stats())
