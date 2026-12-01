#!/usr/bin/env bash
# v2 dev reruns on seeds 0-2 (all frozen models), same chain order as run_all_test.sh. Mult-VAE comes from the
# weight cache (results/v2/cache/multvae), so P2 multvae and route run only where the cache has them (seed 0).
# usage. bash src/v2/run_all_dev.sh   (from the repository root)
set -u
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1
M() { bin/py -c "import json;print(' '.join(json.load(open('results/v2/freeze_v2.json'))['models']['$1']))"; }
B() { bin/py -c "import json;print(' '.join(m for m in json.load(open('results/v2/freeze_v2.json'))['models']['$1'] if m not in ('multvae','route')))"; }
D="bin/py src/v2/dev.py"
mkdir -p logs/v2/dev_rerun
for s in 0 1 2; do
  c0=$((s*4)); c1=$((c0+3))
  taskset -c $c0-$c1 bash -c "$D --protocol P1 --seeds $s --models $(M P1) && $D --protocol P4 --seeds $s --models $(M P4) &&
    $D --protocol P6 --seeds $s --models $(M P6) && $D --protocol P5 --seeds $s --models $(M P5)" > logs/v2/dev_rerun/chain_s$s.log 2>&1 &
done
for s in 0 1 2; do
  c0=$((12+s*4)); c1=$((c0+3))
  if [ "$s" = 0 ]; then MODELS="$(M P2)"; else MODELS="$(B P2)"; fi
  taskset -c $c0-$c1 bash -c "$D --protocol P2 --seeds $s --models $MODELS" > logs/v2/dev_rerun/chain_P2_s$s.log 2>&1 &
done
wait
