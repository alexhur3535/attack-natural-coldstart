"""Export technique texts (name + description, citations removed) in matrix column order,
for the bge-m3 embedding step that runs in a separate torch env (E9).
usage. bin/py src/knowledge/export_texts.py  ->  data/processed/tech_texts.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval import common as C  # noqa: E402

ds, att = C.data(), C.attack()
out = C.ROOT / "data" / "processed" / "tech_texts.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps([{"tid": t, "text": att.text(t)} for t in ds.techs], ensure_ascii=False))
print("wrote", out, len(ds.techs))
