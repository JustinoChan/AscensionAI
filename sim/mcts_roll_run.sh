#!/bin/bash
# MCTS with short C++ play-out leaves (no value net: value-net leaves were ~20x noisier than move gaps), exi1 PUCT prior,
# boss gamma 0.99, 200 simulations x 4 play-outs per leaf, BOSS fights only, vs the stacked mainline 1-ply + gamma 0.99,
# fresh held-out A2+A3 bosses, identical starts. PASS (mcts beats base, p<0.25) -> eval500 vs the stacked mainline (237).
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; MAIN0="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl11/pol_gate.npz POTION_VALUE=10"
for ACT in 2 3; do
  OUT=sim_logs/boss_mroll_a$ACT; NS=$([ $ACT = 2 ] && echo 10 || echo 14)
  for w in $(seq 0 13); do
    env $MAIN0 PRIOR_NET=$P1 PRIOR_MCTS_ROLL=200,4 GATE_ACT=$ACT GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python boss_prior_gate.py $((1005000013 + ACT*10000 + w*31)) $NS $OUT >> $OUT.log 2>/dev/null &
  done; wait
done
python3 boss_prior_report.py sim_logs/boss_mroll_a2 sim_logs/boss_mroll_a3 | tee sim_logs/GATE_mroll.txt
[ "$(tail -1 sim_logs/GATE_mroll.txt | awk '{print $2}')" = mcts ] || exit 0
X="HONEST=1 HONEST_CPP=1 HONEST_K=64 $MAIN0 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99 HONEST_MCTS_BOSS=200 HONEST_MCTS_LEAF_K=4 TRACE=1"
SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_mroll 500 7200 "$X" "stacked mainline + play-out-leaf MCTS in boss fights, eval500"
python3 ledger.py ingest > /dev/null; python3 ledger.py compare eval500_rl11_g99 eval500_mroll | sed -n 1,8p | tee -a sim_logs/GATE_mroll.txt
