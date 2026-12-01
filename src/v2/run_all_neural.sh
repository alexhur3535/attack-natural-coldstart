#!/usr/bin/env bash
# v2 neural baselines on the test seeds 20-24 after the freeze_v2b event (post hoc addition, S3).
# Two GPUs, one chain per seed for P1 -> P4 -> P6 -> P5 and one per seed for P2, chains alternate between the cards.
# Order inside a chain follows the dependencies (P4/P6/P5 reuse the P1 choices of lightgcn, flowcf and multvae_pia,
# P5 needs the P4 and P6 cold choices).
# usage. bash src/v2/run_all_neural.sh   (from the repository root)
set -u
cd "$(dirname "$0")/../.."
export TF_NUM_INTRAOP_THREADS=3 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
MODELS="flowcf alpharec multvae_pia lightgcn"
R="bin/py src/v2/run_neural_v2.py --mode test --device /GPU:0"
mkdir -p logs/v2/neural_test
i=0
for s in 20 21 22 23 24; do
  g=$((i % 2)); c0=$((i*3)); c1=$((c0+2)); i=$((i+1))
  CUDA_VISIBLE_DEVICES=$g nohup taskset -c $c0-$c1 bash -c "
    $R --protocol P1 --seeds $s --models $MODELS &&
    $R --protocol P4 --seeds $s --models $MODELS &&
    $R --protocol P6 --seeds $s --models $MODELS &&
    $R --protocol P5 --seeds $s --models $MODELS" > logs/v2/neural_test/chain_s$s.log 2>&1 &
done
for s in 20 21 22 23 24; do
  g=$((i % 2)); c0=$((i*3)); c1=$((c0+2)); i=$((i+1))
  CUDA_VISIBLE_DEVICES=$g nohup taskset -c $c0-$c1 bash -c "
    $R --protocol P2 --seeds $s --models $MODELS" > logs/v2/neural_test/chain_P2_s$s.log 2>&1 &
done
wait
