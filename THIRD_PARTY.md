# Third-party code, data and models

## Technique Inference Engine (MITRE Center for Threat-Informed Defense)

- Repository https://github.com/center-for-threat-informed-defense/technique-inference-engine, commit
  9dae1530056581c0400df76d3af140658413f210. Apache License 2.0, full text in `LICENSES/TIE-Apache-2.0.txt`.
- Portions adapted (modified) from it
  - `src/models/factor.py` WALS and BPR updates, from `src/tie/recommender/{wals,bpr}_recommender.py`
  - `src/eval/protocols.py` function `p0`, a port of
    `tie.matrix_builder.ReportTechniqueMatrixBuilder.build_train_test_validation`
  - `tests/test_factor.py` reference loop copied from `wals_recommender._update_factor`
- The dataset (`combined_dataset_full_frequency.json`) and the bundled ATT&CK STIX file are not
  redistributed here. See README for how to fetch them at the pinned commit.

## MITRE ATT&CK

`data/processed/tech_emb_bge_m3.npz` holds embeddings of ATT&CK technique names and descriptions
(Enterprise ATT&CK 20.1). Terms of use at https://attack.mitre.org/resources/legal-and-branding/terms-of-use/

> The MITRE Corporation (MITRE) hereby grants you a non-exclusive, royalty-free license to use ATT&CK® for
> research, development, and commercial purposes. Any copy you make for such purposes is authorized
> provided that you reproduce MITRE's copyright designation and this license in any such copy.
>
> "© 2026 The MITRE Corporation. This work is reproduced and distributed with the permission of The MITRE
> Corporation."

## BAAI/bge-m3

The embeddings above were computed with https://huggingface.co/BAAI/bge-m3 at revision
5617a9f61b028005a4858fdac845db406aefb181 (MIT license). The model itself is not redistributed.
