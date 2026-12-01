"""ATT&CK STIX parsing (enterprise-attack.json bundled with TIE, ATT&CK 20.1)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from src.data.dataset import STIX_JSON


def ext_id(o):
    return next((r["external_id"] for r in o.get("external_references", [])
                 if r.get("source_name") == "mitre-attack"), None)


@dataclass
class Attack:
    objs: list
    by_id: dict          # stix id -> object
    tech: dict           # technique ID -> attack-pattern (active only)
    tactic_order: list   # tactic shortnames in matrix order

    def tactics(self, tid):
        o = self.tech.get(tid)
        if not o:
            return []
        return [p["phase_name"] for p in o.get("kill_chain_phases", [])
                if p.get("kill_chain_name") == "mitre-attack"]

    def text(self, tid):
        o = self.tech.get(tid)
        if not o:
            return tid
        return o.get("name", "") + ". " + re.sub(r"\(Citation:[^)]*\)", " ", o.get("description", ""))

    def relationships(self, rtype):
        return [o for o in self.objs if o.get("type") == "relationship"
                and o.get("relationship_type") == rtype
                and not o.get("revoked") and not o.get("x_mitre_deprecated")]


def load(path=STIX_JSON) -> Attack:
    objs = json.load(open(path))["objects"]
    by_id = {o["id"]: o for o in objs}
    tech = {}
    for o in objs:
        if o.get("type") == "attack-pattern" and not o.get("revoked") and not o.get("x_mitre_deprecated"):
            t = ext_id(o)
            if t:
                tech[t] = o
    mat = [o for o in objs if o.get("type") == "x-mitre-matrix"]
    order = [by_id[i]["x_mitre_shortname"] for i in mat[0]["tactic_refs"]]
    return Attack(objs, by_id, tech, order)
