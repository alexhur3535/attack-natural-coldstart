"""TIE report-technique data loading.

Builds the binary report x technique matrix X, the technique catalogue, and the
reference-URL components used by the source-disjoint protocol (P2).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "tie"
DATA_JSON = RAW / "combined_dataset_full_frequency.json"
STIX_JSON = RAW / "enterprise-attack.json"


def norm_url(u: str) -> str:
    """Same normalisation as the diagnostic probe (src/probe/tie_baselines.py)."""
    u = u.strip().lower()
    u = re.sub(r"^https?://(www\.)?", "", u)
    return u.split("#")[0].split("?")[0].rstrip("/")


@dataclass
class Dataset:
    reports: list
    techs: list            # sorted technique IDs (catalogue)
    tidx: dict             # technique ID -> column
    X: np.ndarray          # (n_reports, n_techs) float64 binary
    urls: list = field(default_factory=list)   # per report: set of normalised URLs
    comp: np.ndarray = None                    # per report: URL-sharing component id

    @property
    def n(self) -> int:
        return len(self.techs)


def _components(urls: list) -> np.ndarray:
    parent = list(range(len(urls)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    seen = {}
    for u, us in enumerate(urls):
        for k in sorted(us):
            if k in seen:
                ra, rb = find(u), find(seen[k])
                if ra != rb:
                    parent[ra] = rb
            else:
                seen[k] = u
    return np.array([find(u) for u in range(len(urls))])


def load(path: Path = DATA_JSON) -> Dataset:
    R = json.load(open(path))["reports"]
    techs = sorted({t for r in R for t in r["mitre_techniques"]})
    tidx = {t: i for i, t in enumerate(techs)}
    X = np.zeros((len(R), len(techs)), dtype=np.float64)
    for u, r in enumerate(R):
        for t in r["mitre_techniques"]:
            X[u, tidx[t]] = 1.0
    urls = []
    for r in R:
        s = set()
        for ref in r.get("references", []):
            k = norm_url(ref.get("url", "") or "")
            if k:
                s.add(k)
        urls.append(s)
    return Dataset(R, techs, tidx, X, urls, _components(urls))
