#!/bin/bash
# 100 fresh seeds (1018000013 + i*434, logged in SEED_SETS.md) x {greedy exi1 no-search, 1-ply K=4, 1-ply K=8}, rl15 deck policy,
# 2 single-threaded processes at nice 19 (50 seeds each), so the running queue is not slowed.
cd "$HOME/sts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P1=nets/exi1/rollout.npz
export MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl15/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99
O=sim_logs/bench_selfplay; mkdir -p $O
for half in 0 1; do
  ( for mode in greedy k4 k8; do nice -n 19 .venv/bin/python bench_selfplay.py $mode $((1018000013 + half*50*434)) 50 $O/$mode.jsonl >> $O/log_$half.txt 2>&1; done ) &
done; wait
