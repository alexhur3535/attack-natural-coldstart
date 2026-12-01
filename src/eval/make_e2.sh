#!/usr/bin/env bash
# E2 and T2. Aggregate all tested models per protocol (ref ease and ref lightgcn), then build
# results/tables/T2_main.{csv,tex}, T2_main_ci.tex and results/factsheets/E2_main.md.
# usage. bash src/eval/make_e2.sh [P0 P1 P2 P3]
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PROTOS=${*:-P0 P1 P2 P3}
ALL="pop iknn tie_wals wmf bpr multvae lightgcn ease ease_pop krease_th krease_th"
CRIT="overall overall overall overall overall overall overall overall overall overall tail"
for P in $PROTOS; do
  models=() crits=()
  read -r -a M <<< "$ALL"; read -r -a K <<< "$CRIT"
  for i in "${!M[@]}"; do
    if [ -f "results/runs/$P/seed9/${M[$i]}__${K[$i]}.npz" ]; then models+=("${M[$i]}"); crits+=("${K[$i]}"); fi
  done
  modes=excl; [ "$P" = P0 ] && modes="tie excl"
  for mode in $modes; do
    sfx=""; [ "$P" = P0 ] && sfx="_$mode"
    bin/py src/eval/aggregate.py --protocol $P --mode $mode --models "${models[@]}" --criteria "${crits[@]}" \
      --ref ease --out results/tables/E2_${P}${sfx} > /dev/null
    if [[ " ${models[*]} " == *" lightgcn "* ]]; then
      bin/py src/eval/aggregate.py --protocol $P --mode $mode --models lightgcn multvae bpr krease_th krease_th \
        --criteria overall overall overall overall tail --ref lightgcn --out results/tables/E2_${P}${sfx}_reflgcn > /dev/null 2>&1 || true
    fi
  done
done
bin/py src/eval/make_t2.py
