#!/usr/bin/env bash
# E11 (post hoc, 11/20). KR-EASE against the score-level fusion baseline (fusion_th) and the
# matched-ridge control (ease_mr), paired per criterion, ref krease_th. P4 ref krease_th@prop.
# Writes results/tables/E11_* and results/factsheets/E11_controls.md.
# usage. bash src/eval/make_e11.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for P in P0 P1 P2 P3; do
  modes=excl; [ "$P" = P0 ] && modes="tie excl"
  for mode in $modes; do
    sfx=""; [ "$P" = P0 ] && sfx="_$mode"
    bin/py src/eval/aggregate.py --protocol $P --mode $mode --models krease_th fusion_th ease_mr ease \
      --criteria overall overall overall overall --ref krease_th --out results/tables/E11_${P}${sfx}_overall > /dev/null
    bin/py src/eval/aggregate.py --protocol $P --mode $mode --models krease_th fusion_th ease_mr \
      --criteria tail tail tail --ref krease_th --out results/tables/E11_${P}${sfx}_tail > /dev/null
  done
done
for mode in excl all; do
  sfx=""; [ $mode = all ] && sfx="_all"
  bin/py src/eval/aggregate.py --protocol P4 --seeds 10 11 12 13 14 --mode $mode \
    --models krease_th@prop fusion_th content_th krease_th ease_mr --criteria overall overall overall overall overall \
    --ref krease_th@prop --out results/tables/E11_P4${sfx} > /dev/null
done
bin/py src/eval/factsheet_e11.py
