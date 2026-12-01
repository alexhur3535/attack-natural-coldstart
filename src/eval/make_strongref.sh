#!/usr/bin/env bash
# Paired comparisons of KR-EASE against the strongest baseline per metric, from existing test outputs
# (no new test run). P1, P2 against Mult-VAE (best overall R@20). P3 against BPR (best rare R@20).
# Then per-seed signs and the factsheet results/factsheets/E2b_strong_ref.md.
# usage. bash src/eval/make_strongref.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for P in P1 P2; do
  bin/py src/eval/aggregate.py --protocol $P --models multvae krease_th krease_th lightgcn bpr \
    --criteria overall overall tail overall overall --ref multvae --out results/tables/E2_${P}_refmultvae > /dev/null
done
bin/py src/eval/aggregate.py --protocol P3 --models bpr krease_th krease_th multvae iknn \
  --criteria overall overall tail overall overall --ref bpr --out results/tables/E2_P3_refbpr > /dev/null
bin/py src/eval/factsheet_strongref.py
