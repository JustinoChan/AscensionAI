#!/bin/bash
# Calibrate the continuation gate on known answers: arms whose eval500 already said "no gain" (K=128 boss search: 230 vs 232;
# 2-ply + gamma: ~= gamma alone) vs the stacked mainline, Act 2 boss -> end of run, 140 fresh seeds. Compare with the
# MCTS continuation gate (job 162) and with what the boss gates said (K=128 p=0.14, 2-ply+gamma p=0.019 -- both "pass").
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl15/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99"
OUT=sim_logs/cont_calib
for w in $(seq 0 13); do
  env $MAIN PRIOR_NET=$P1 PRIOR_CALIB=1 CONT_FROM_ACT=2 GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python cont_gate.py $((1009000013 + w*31)) 10 $OUT >> $OUT.log 2>/dev/null &
done; wait
python3 cont_report.py $OUT | tee sim_logs/GATE_cont_calib.txt
