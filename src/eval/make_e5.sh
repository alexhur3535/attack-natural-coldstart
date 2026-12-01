#!/usr/bin/env bash
# E5 and T4. P4 cold-start on the fresh seeds 10 to 14 (common.P4_SEEDS). Aggregates every tested model
# on cold targets (mode excl, P4 target mask) and on all hidden targets (mode all), then builds
# results/tables/T4_coldstart.{csv,tex}, T4_coldstart_seed.tex and results/factsheets/E5_coldstart.md.
# usage. bash src/eval/make_e5.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
SEEDS="10 11 12 13 14"
ALL="pop iknn tie_wals wmf bpr multvae lightgcn ease ease_pop content_th krease_th krease_th@scale krease_th@prop krease_th krease_th@scale krease_th@prop"
CRIT="overall overall overall overall overall overall overall overall overall overall overall overall overall tail tail tail"
models=() crits=()
read -r -a M <<< "$ALL"; read -r -a K <<< "$CRIT"
for i in "${!M[@]}"; do
  ok=1
  for s in $SEEDS; do [ -f "results/runs/P4/seed$s/${M[$i]}__${K[$i]}.npz" ] || ok=0; done
  if [ $ok = 1 ]; then models+=("${M[$i]}"); crits+=("${K[$i]}"); fi
done
for mode in excl all; do
  sfx=""; [ $mode = all ] && sfx="_all"
  bin/py src/eval/aggregate.py --protocol P4 --seeds $SEEDS --mode $mode --models "${models[@]}" --criteria "${crits[@]}" \
    --ref krease_th --out results/tables/E5_P4_s10-14${sfx} > /dev/null
done
bin/py src/eval/aggregate.py --protocol P4 --seeds $SEEDS --mode excl \
  --models content_th krease_th@scale krease_th@prop krease_th@scale krease_th@prop \
  --criteria overall overall overall tail tail --ref content_th --out results/tables/E5_P4_s10-14_refcontent > /dev/null
bin/py src/eval/make_t4.py
