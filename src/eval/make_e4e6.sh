#!/usr/bin/env bash
# E4 (knowledge-source ablation) and E6 (usage-graph leakage) aggregates on P1 and P2, both selection
# criteria, written to $OUT (default results/tables). Same commands as the original 11/18 runs, the model
# lists are in the row order of the shipped CSVs. T3 and T5 are then built by src/eval/make_t3t5.py.
# usage. bash src/eval/make_e4e6.sh [P1 P2]      (OUT=dir to write elsewhere)
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
OUT=${OUT:-results/tables}
mkdir -p "$OUT"
ADD="ease krease_txt krease_hier krease_tac krease_dc krease_mit krease_use krease_th krease_all krease_emb krease_eh"
LOO="krease_all krease_all-txt krease_all-hier krease_all-tac krease_all-dc krease_all-mit"
LEAK="ease krease_use krease_useleak krease_th krease_th+use krease_th+useleak krease_all krease_all+use krease_all+useleak"
for P in ${*:-P1 P2}; do
  for c in overall tail; do
    bin/py src/eval/aggregate.py --protocol $P --models $ADD --criterion $c --ref ease --out "$OUT/E4_${P}_add_$c"
    bin/py src/eval/aggregate.py --protocol $P --models $LOO --criterion $c --ref krease_all --out "$OUT/E4_${P}_loo_$c"
    bin/py src/eval/aggregate.py --protocol $P --models $LEAK --criterion $c --ref ease --out "$OUT/E6_${P}_$c"
    bin/py src/eval/e6_urlsplit.py --protocol $P --criterion $c \
      --models ease krease_use krease_useleak krease_th krease_th+use krease_th+useleak \
      --pairs krease_useleak:krease_use krease_th+useleak:krease_th+use krease_th+use:krease_th \
              krease_all+useleak:krease_all+use \
      --out "$OUT/E6_${P}_urlsplit_$c"
  done
done
