#!/bin/bash
# AlphaZero loop, iteration 1: (1) 8 h honest MCTS boss self-play with the current nets (value nets/val1, prior exi1,
# 300 sims, boss gamma 0.99), recording visit counts and REALIZED fight returns; (2) retrain V on realized returns (+30%
# batches of the old K=64 search values) and pi on visit counts, warm-started; (3) pair boss gate on fresh held-out
# A2+A3 bosses: MCTS(new V, new pi) vs MCTS(val1, exi1) vs 1-ply+gamma (base); PASS only if MCTS(new) beats 1-ply+gamma -> eval500 of the stacked mainline + MCTS(new nets) vs 237.
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; V1=nets/val1/value.npz; N=nets/az1; D=sim_logs/az1; mkdir -p $N $D
MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl11/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99"
for w in $(seq 0 13); do
  env $MAIN AZ_VALUE=$V1 AZ_PRIOR=$P1 AZ_SIMS=300 AZ_EPS=2 GATE_SEEDSTEP=434 timeout 8h nice -n 5 .venv/bin/python az_collect.py $((1001000001 + w*31)) 500 $D/data >> $D/collect.log 2>/dev/null &
done; wait
rm -f $D/data/*.tmp.npz
AZ_MIX_DIRS=sim_logs/exi2/data,sim_logs/exi3/data,sim_logs/exi5/data,sim_logs/exi_bf/data .venv_train/bin/python az_train.py $V1 $P1 $N/value.npz $N/policy.npz $D/data 2>&1 | tee $N/train.log
MAIN0="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl11/pol_gate.npz POTION_VALUE=10"
for ACT in 2 3; do
  OUT=sim_logs/boss_az1_a$ACT; NS=$([ $ACT = 2 ] && echo 10 || echo 14)
  for w in $(seq 0 13); do
    env $MAIN0 PRIOR_NET=$P1 PRIOR_AZ_1PLY=1 PRIOR_AZ=$V1,$P1,$N/value.npz,$N/policy.npz PRIOR_MCTS_SIMS=400 GATE_ACT=$ACT GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python boss_prior_gate.py $((1002000013 + ACT*10000 + w*31)) $NS $OUT >> $OUT.log 2>/dev/null &
  done; wait
done
python3 boss_prior_report.py sim_logs/boss_az1_a2 sim_logs/boss_az1_a3 | tee sim_logs/GATE_az1.txt
[ "$(tail -1 sim_logs/GATE_az1.txt | awk '{print $2}')" = mcts ] || exit 0
X="HONEST=1 HONEST_CPP=1 HONEST_K=64 $MAIN HONEST_MCTS_BOSS=400 HONEST_VALUE_NET=$N/value.npz TRACE=1"
X=$(echo "$X" | sed "s|HONEST_ROOT_NET=$P1|HONEST_ROOT_NET=$N/policy.npz|")
SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_az1 500 7200 "$X" "stacked mainline + AlphaZero iteration 1 MCTS in boss fights, eval500"
python3 ledger.py ingest > /dev/null; python3 ledger.py compare eval500_rl11_g99 eval500_az1 | sed -n 1,8p | tee -a sim_logs/GATE_az1.txt
