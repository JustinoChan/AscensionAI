#!/bin/bash
# P1 warm-start data: stacked mainline at K=8 on training seeds 2000000013 + w*7 + i*4337 (w = worker), logged actions + roots.
# Usage: ./p1_teacher.sh NWORKERS NPER [NICE]
cd "$HOME/sts"
P1=nets/exi1/rollout.npz
export OMP_NUM_THREADS=1 MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl15/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99 HONEST_K=8
OUT=sim_logs/p1_teacher; mkdir -p $OUT
for w in $(seq 0 $(( $1 - 1 ))); do
  nice -n ${3:-19} .venv/bin/python p1_teacher.py $((2000000013 + w*7)) $2 4337 $OUT/data >> $OUT/log_$w.txt 2>&1 &
done; wait
