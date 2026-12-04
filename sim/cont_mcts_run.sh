#!/bin/bash
# Continuation gate for the debugged MCTS (calibration: does it predict the eval500 result that the boss gate missed?):
# 140 fresh seeds; each arm plays the run identically to the mainline until the Act 2 boss, then uses its combat setting for
# the rest of the run (Act 2 boss -> end). Arms: mainline (rl15, 1-ply + gamma) vs MCTS depth 3 vs MCTS depth 40.
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl15/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99"
OUT=sim_logs/cont_mfix
for w in $(seq 0 13); do
  env $MAIN PRIOR_NET=$P1 PRIOR_MCTS_FIXED=1 CONT_FROM_ACT=2 GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python cont_gate.py $((1008000013 + w*31)) 10 $OUT >> $OUT.log 2>/dev/null &
done; wait
python3 cont_report.py $OUT | tee sim_logs/GATE_cont_mfix.txt
