# Code release. Natural cold start and knowledge attribution for ATT&CK technique inference

Code, frozen configurations, the audit log and the per-report test outputs behind every table and figure of the
submission. Third-party material is listed in `THIRD_PARTY.md`.

## What is frozen, and how to check it

- `results/v2/freeze_v2.json` holds the protocol, model roster, comparison families F1 to F3 and predictions. Its
  SHA-256 and the SHA-256 of 18 code files were written to `results/v2/audit_log.jsonl` (event `freeze_v2`)
  before any test seed (20 to 24) was run. Every test run appends a `test_v2` event to the same log.
- `results/v2/freeze_v2b.json` and `results/v2/freeze_v2c.json` are later, separate freeze events for analyses that
  were added after the frozen test results were known (neural baselines, review checks). Their runs are logged
  with `post_hoc` true.
- To check, recompute the hashes with `sha256sum` and compare them with the `code_sha256` fields of the freeze
  events. A (protocol, seed, model) already in the audit log is skipped unless `--rerun-reason` is given, and a
  rerun is logged as post hoc.

## Environment

- Python 3.11, packages pinned in `requirements-krease.txt` (TensorFlow 2.16.1 with the pip CUDA libraries is used
  only by the neural baselines. The closed-form models run on CPU).
- `bin/py` runs the env's Python in isolated mode (`-I`) and reads the env root from `KREASE_ENV`.

```bash
conda create -n krease python=3.11 && conda activate krease
pip install -r requirements-krease.txt
export KREASE_ENV=$CONDA_PREFIX
```

## Data

The TIE dataset and its bundled ATT&CK file (Enterprise 20.1) at commit `9dae153`. Not redistributed here.

```bash
git clone https://github.com/center-for-threat-informed-defense/technique-inference-engine tie
git -C tie checkout 9dae1530056581c0400df76d3af140658413f210
mkdir -p data/raw/tie
cp tie/data/combined_dataset_full_frequency.json tie/data/stix/enterprise-attack.json tie/LICENSE.txt data/raw/tie/
(cd data/raw/tie && sha256sum -c SHA256SUMS)
```

`data/processed/tech_emb_bge_m3.npz` (bge-m3 embeddings of the technique descriptions) is shipped, so the
embedding model is not needed.

KD2's external check uses the MITRE D3FEND 1.6.0 mappings of ATT&CK techniques, collected from
`https://d3fend.mitre.org/api/offensive-technique/attack/{TID}.json` for every active Enterprise technique and
merged into `data/raw/d3fend/d3fend-attack-mappings_v1.6.0_attack19.1.csv` (SHA-256 `56da8c48...29185e2`). In this
release the path in `src/v2/kd.py` (line 32) points to that location. It is the only line that differs from the
hashed file in the audit log.

## Layout

| Path | Content |
|---|---|
| `src/v2/protocols_v2.py` | P5 (techniques created on or after 2022-01-01) and P6 (frequency-matched random cold set). P1, P2, P4 are in `src/eval/protocols.py` |
| `src/v2/kplae.py` | column-wise closed form (KP-LAE) and its special cases |
| `src/v2/baselines.py` | RP3beta, RP3beta-K and the other baselines |
| `src/v2/dev.py` | grids, selection rules, scoring with exact tie handling, evaluation |
| `src/v2/run_test_v2.py` | locked test runner (checks the freeze hashes, appends to the audit log) |
| `src/v2/neural_v2.py`, `src/v2/run_neural_v2.py` | LightGCN, FlowCF, Mult-VAE with PIA, AlphaRec-style (post hoc, `freeze_v2b`) |
| `src/v2/attrib.py` | KD5 exact Shapley values over the six relations |
| `src/v2/kd.py`, `src/v2/kd6_posthoc.py` | KD1 to KD3, KD6 |
| `src/v2/review_v2c.py`, `src/v2/review_sens.py`, `src/v2/review_diag.py` | post hoc review checks (`freeze_v2c`) |
| `src/v2/aggregate_v2.py`, `src/v2/aggregate_v2b.py` | seed-stratified paired bootstrap, Holm correction, family tables |
| `src/v2/tables_v2.py`, `src/v2/figs_v2.py` | LaTeX tables and figures of the paper |
| `src/eval/metrics.py` | Recall, NDCG, rare and cold metrics with `ties='expected'` |
| `results/v2/test`, `results/v2/runs` | per-seed test results and per-report metric arrays (input of all aggregates) |
| `results/v2/test_attrib`, `results/v2/kd`, `results/v2/review_sens` | attribution and knowledge-discovery outputs |
| `results/v2/dev` | development-seed (0 to 2) grids and selections |
| `results/v2/tables`, `results/v2/figures` | generated tables and figures |

Seeds. 0 to 2 development only, 20 to 24 test.

## Reproduce

```bash
bin/py -m pytest -q tests/test_v2.py                           # closed form special cases, protocols, metrics
bash src/v2/run_all_test.sh                                    # closed-form test runs (the shipped audit log
                                                               # already holds them, so they are skipped)
bash src/v2/run_all_neural.sh                                  # neural baselines (GPU)
bin/py src/v2/attrib.py --mode test --protocols P1 P6 P5 --seeds 20 21 22 23 24
bin/py src/v2/kd.py && bin/py src/v2/kd6_posthoc.py
bin/py src/v2/aggregate_v2.py && bin/py src/v2/aggregate_v2b.py
bin/py src/v2/tables_v2.py && bin/py src/v2/figs_v2.py
```

Table 1, 2, 3 and 4 come from `tables_v2.py`, Fig. 1 and 2 from `figs_v2.py`.
