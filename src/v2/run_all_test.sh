#!/usr/bin/env bash
# v2 test runs on seeds 20-24 after the freeze. One chain per seed for P1/P4/P6/P5 and one per seed for P2,
# 3 cores each (10 chains on 32 cores). Order inside a chain follows the dependencies of dev.run
# (+cal, +prop and route need P1 bases, P5 needs the P4 and P6 cold choices, route needs Mult-VAE).
# usage. bash src/v2/run_all_test.sh   (from the repository root)
set -u
cd "$(dirname "$0")/../.."
# CPU only. With a full GPU, TensorFlow fails at CUDA init (P6 dev seed 0 died this way on 2026-11-28)
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 TF_NUM_INTRAOP_THREADS=3 TF_NUM_INTEROP_THREADS=1
M() { bin/py -c "import json,sys;print(' '.join(m for m in json.load(open('results/v2/freeze_v2.json'))['models']['$1'] if m not in ('multvae','route')))"; }
WARM=$(M P1); COLD=$(M P4)
R="bin/py src/v2/run_test_v2.py"
mkdir -p logs/v2/test
i=0
for s in 20 21 22 23 24; do
  c0=$((i*3)); c1=$((c0+2)); i=$((i+1))
  nohup taskset -c $c0-$c1 bash -c "
    $R --protocol P1 --seeds $s --models $WARM &&
    $R --protocol P4 --seeds $s --models $COLD &&
    $R --protocol P6 --seeds $s --models $COLD &&
    $R --protocol P5 --seeds $s --models $COLD &&
    $R --protocol P1 --seeds $s --models multvae route &&
    $R --protocol P4 --seeds $s --models multvae route &&
    $R --protocol P6 --seeds $s --models multvae route &&
    $R --protocol P5 --seeds $s --models multvae route" > logs/v2/test/chain_s$s.log 2>&1 &
done
for s in 20 21 22 23 24; do
  c0=$((i*3)); c1=$((c0+2)); i=$((i+1))
  nohup taskset -c $c0-$c1 bash -c "
    $R --protocol P2 --seeds $s --models $WARM &&
    $R --protocol P2 --seeds $s --models multvae route" > logs/v2/test/chain_P2_s$s.log 2>&1 &
done
wait
