#!/bin/bash
# Strong-player value/policy step (coordinator 2026-12-01): (1) 6 h collection with the stacked mainline (1-ply + gamma
# 0.99) in Act 2/3 boss AND elite fights, 2 determinized episodes each: obs, 1-ply soft-Q, potions, realized returns;
# (2) train V on realized returns (+30% batches of old K=64 search values) and pi on soft 1-ply Q, warm-started from
# val1/exi1 (held-out MAE / agreement reported vs val1/exi1); (3) 3-way boss gate on fresh held-out A2+A3 bosses:
# 1-ply+gamma (base) vs MCTS(new V, exi1) vs MCTS(new V, new pi, leaf potion term 10). PASS = an MCTS arm beats 1-ply+gamma
# (p<0.25) -> eval500 vs the stacked mainline (237).
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; V1=nets/val1/value.npz; N=nets/az1p; D=sim_logs/az1p; mkdir -p $N $D
MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl11/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99"
for w in $(seq 0 13); do
  env $MAIN AZ_EPS=2 AZ_ROOMS=BOSS,ELITE GATE_SEEDSTEP=434 timeout 6h nice -n 5 .venv/bin/python az_collect1p.py $((1003000001 + w*31)) 500 $D/data >> $D/collect.log 2>/dev/null &
done; wait
rm -f $D/data/*.tmp.npz
AZ_MIX_DIRS=sim_logs/exi2/data,sim_logs/exi3/data,sim_logs/exi5/data,sim_logs/exi_bf/data .venv_train/bin/python az_train1p.py $V1 $P1 $N/value.npz $N/policy.npz $D/data 2>&1 | tee $N/train.log
MAIN0="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl11/pol_gate.npz POTION_VALUE=10"
for ACT in 2 3; do
  OUT=sim_logs/boss_az1p_a$ACT; NS=$([ $ACT = 2 ] && echo 10 || echo 14)
  for w in $(seq 0 13); do
    env $MAIN0 PRIOR_NET=$P1 PRIOR_AZ1P=$N/value.npz,$N/policy.npz PRIOR_MCTS_SIMS=400 GATE_ACT=$ACT GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python boss_prior_gate.py $((1004000013 + ACT*10000 + w*31)) $NS $OUT >> $OUT.log 2>/dev/null &
  done; wait
done
python3 boss_prior_report.py sim_logs/boss_az1p_a2 sim_logs/boss_az1p_a3 | tee sim_logs/GATE_az1p.txt
B=$(tail -1 sim_logs/GATE_az1p.txt | awk '{print $2}'); [ "$B" = base ] && exit 0
PN=$P1; PL=0; [ "$B" = mcts ] && { PN=$N/policy.npz; PL=10; }
X="HONEST=1 HONEST_CPP=1 HONEST_K=64 $MAIN HONEST_MCTS_BOSS=400 HONEST_VALUE_NET=$N/value.npz HONEST_MCTS_POT_LEAF=$PL TRACE=1"
X=$(echo "$X" | sed "s|HONEST_ROOT_NET=$P1|HONEST_ROOT_NET=$PN|")
SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_az1p_$B 500 7200 "$X" "stacked mainline + MCTS ($B) in boss fights, eval500"
python3 ledger.py ingest > /dev/null; python3 ledger.py compare eval500_rl11_g99 eval500_az1p_$B | sed -n 1,8p | tee -a sim_logs/GATE_az1p.txt
