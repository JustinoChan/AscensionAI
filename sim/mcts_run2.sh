#!/bin/bash
# Combat methodology step 1: honest IS-MCTS with a value net (nets/val1/value.npz, trained on max_a Q of ~700k honest
# K=64-labelled states) and the exi1 policy prior, BOSS fights only, vs the 2-ply (4,16,3)+gamma 0.99 boss search vs the
# 1-ply mainline, on fresh held-out A2+A3 bosses with identical starts and samples (time per fight reported).
# PASS (mcts best, p<0.25 vs base) -> eval500 vs the stacked mainline (eval500_rl11_g99, 237).
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; VN=nets/val1/value.npz; MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl11/pol_gate.npz POTION_VALUE=10"
[ -f $VN ] || { echo "no value net"; exit 1; }
for ACT in 2 3; do
  OUT=sim_logs/boss_mcts2_a$ACT; NS=$([ $ACT = 2 ] && echo 10 || echo 14)
  for w in $(seq 0 13); do
    env $MAIN PRIOR_NET=$P1 PRIOR_MCTS=$VN PRIOR_MCTS_BASEG=1 PRIOR_MCTS_SIMS=${SIMS:-300} GATE_ACT=$ACT GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python boss_prior_gate.py $((999999513 + ACT*10000 + w*31)) $NS $OUT >> $OUT.log 2>/dev/null &
  done; wait
done
python3 boss_prior_report.py sim_logs/boss_mcts2_a2 sim_logs/boss_mcts2_a3 | tee sim_logs/GATE_mcts2.txt
[ "$(tail -1 sim_logs/GATE_mcts2.txt | awk '{print $2}')" = mcts ] || exit 0
X="HONEST=1 HONEST_CPP=1 HONEST_K=64 HONEST_MCTS_BOSS=${SIMS:-300} HONEST_VALUE_NET=$VN HONEST_GAMMA_BOSS=0.99 $MAIN HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 TRACE=1"
SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_rl11g_mcts 500 7200 "$X" "round 11 mainline + value-net MCTS in boss fights, eval500"
python3 ledger.py ingest > /dev/null; python3 ledger.py compare eval500_rl11_g99 eval500_rl11g_mcts | sed -n 1,8p | tee -a sim_logs/GATE_mcts2.txt
