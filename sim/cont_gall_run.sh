#!/bin/bash
# gamma 0.99 in ALL fights (hallway + elite + boss) vs the stacked mainline (gamma 0.99 at bosses only), continuation gate
# from the first fight of Act 2 to the end of the run (CONT_FROM_ROOM=ANY), 280 fresh seeds, paired, scored by run wins.
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl15/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99"
OUT=sim_logs/cont_gall
for w in $(seq 0 13); do
  env $MAIN PRIOR_NET=$P1 PRIOR_GALL=1 CONT_FROM_ACT=2 CONT_FROM_ROOM=ANY GATE_SEEDSTEP=434 timeout 18h nice -n 5 .venv/bin/python cont_gate.py $((1012000013 + w*31)) 20 $OUT >> $OUT.log 2>/dev/null &
done; wait
python3 cont_report.py $OUT | sed 's/reached the Act 2 boss/reached Act 2/' | tee sim_logs/GATE_cont_gall.txt
