"""T1 data statistics -> results/tables/T1_data.csv and .tex (numbers only)."""
import collections
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402
from src.data.dataset import norm_url  # noqa: E402
from src.knowledge import matrices as KM  # noqa: E402

ds, att = C.data(), C.attack()
X = ds.X
freq = X.sum(0)
per = X.sum(1)
rows = []
add = lambda k, v: rows.append((k, v))
add("reports", len(X))
add("techniques (columns)", ds.n)
add("parent techniques", sum("." not in t for t in ds.techs))
add("sub-techniques", sum("." in t for t in ds.techs))
add("report-technique observations", int(X.sum()))
add("techniques per report, median", float(np.median(per)))
add("techniques per report, mean", round(float(per.mean()), 2))
add("reports with >= 2 techniques", int((per >= 2).sum()))
add("matrix density", round(float(X.mean()), 4))
for name, n in collections.Counter(r["origin_of_data"] for r in ds.reports).most_common():
    add(f"origin. {name}", n)
for lo, hi in ((0, 5), (5, 20), (20, 100), (100, 500), (500, 10**9)):
    m = (freq >= lo) & (freq < hi)
    add(f"techniques with frequency in [{lo}, {hi if hi < 10**9 else 'inf'})", int(m.sum()))
add("share of observations on top-10% techniques", round(float(np.sort(freq)[::-1][: int(0.1 * ds.n)].sum() / freq.sum()), 3))
add("ATT&CK 20.1 active techniques", len(att.tech))
cited = {norm_url(x["url"]) for o in att.objs for x in o.get("external_references", []) if x.get("url")}
share = np.array([bool(u & cited) for u in ds.urls])
add("reports citing a URL also cited by ATT&CK", int(share.sum()))
add("share of reports citing a URL also cited by ATT&CK", round(float(share.mean()), 3))
use_urls = set().union(*[r[2] for r in KM.use_relations(ds.techs, att)])
s2 = np.array([bool(u & use_urls) for u in ds.urls])
add("reports citing a URL of an ATT&CK uses relationship", int(s2.sum()))
sizes = np.bincount(np.unique(ds.comp, return_inverse=True)[1])
add("URL-sharing groups (P2 units)", len(sizes))
add("largest URL-sharing group (reports)", int(sizes.max()))
add("reports in multi-report groups", int(sizes[sizes > 1].sum()))
out = C.ROOT / "results" / "tables"
out.mkdir(parents=True, exist_ok=True)
with open(out / "T1_data.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["statistic", "value"]); w.writerows(rows)
esc = lambda s: str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
tex = ["\\begin{tabular}{lr}", "\\toprule", "Statistic & Value \\\\", "\\midrule"]
tex += [f"{esc(k)} & {v:,} \\\\" if isinstance(v, int) else f"{esc(k)} & {v} \\\\" for k, v in rows]
tex += ["\\bottomrule", "\\end{tabular}"]
(out / "T1_data.tex").write_text("\n".join(tex) + "\n")
for k, v in rows: print(f"{k:60s} {v}")
