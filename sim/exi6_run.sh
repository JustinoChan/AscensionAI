#!/bin/bash
# Combat retrain under the new stack (alternating loop): (1) 8 h ExIt label collection on the mainline's live root states
# (rl15 decks, exi1 prior c=5 + play-outs, boss gamma 0.99; EXI_ACT=search), honest K=64 soft-Q labels with exi1 play-outs,
# boss labels at gamma 0.99 (EXI_GAMMA_SEARCH); (2) train exi6 warm from exi1 (soft targets tau 1, 20 epochs) on exi6 + exi3;
# (3) continuation gate (Act 2 boss -> end, 140 fresh seeds): exi1 vs exi6 as root prior c=5 + play-outs.
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; D=sim_logs/exi6; N=nets/exi6; mkdir -p $D $N
MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl15/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99"
for w in $(seq 0 13); do
  env $MAIN EXI_ACT=search EXI_GAMMA_SEARCH=1 EXI_K=64 EXI_RUN_K=16 EXI_EPS=2 EXI_SEEDSTEP=434 timeout 8h nice -n 5 .venv/bin/python exi_collect.py $P1 $((1010000001 + w*31)) 500 $D/data >> $D/collect.log 2>/dev/null &
done; wait
rm -f $D/data/*.tmp.npz
EXI_TAU=1 EXI_EPOCHS=20 .venv_train/bin/python exi_train.py $P1 $N/rollout.npz $D/data sim_logs/exi3/data 2>&1 | tee $N/train.log
OUT=sim_logs/cont_exi6
for w in $(seq 0 13); do
  env $MAIN PRIOR_NET=$P1 PRIOR_PAIRG=$N/rollout.npz CONT_FROM_ACT=2 GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python cont_gate.py $((1011000013 + w*31)) 10 $OUT >> $OUT.log 2>/dev/null &
done; wait
python3 cont_report.py $OUT | tee sim_logs/GATE_cont_exi6.txt
