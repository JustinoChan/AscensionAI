#!/bin/bash
# Pair boss gate for the debugged MCTS (docs/experiments/mcts_debug_2026-12-02.md): 200 sims x 4 play-outs, equal root
# visits, root-score pick (mean Q + c log pi), 1-ply root top-K, no potions below the root, boss gamma 0.99; depth 3 ("mcts")
# and depth 40 ("mcts0") vs the stacked mainline 1-ply + gamma 0.99 (deck policy rl15), fresh held-out A2+A3 bosses.
# PASS (an MCTS arm beats base, p<0.25) -> eval500 vs the stacked mainline's eval500 (eval500_rl15_main, 257).
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; MAIN0="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl15/pol_gate.npz POTION_VALUE=10"
for ACT in 2 3; do
  OUT=sim_logs/boss_mfix_a$ACT; NS=$([ $ACT = 2 ] && echo 10 || echo 14)
  for w in $(seq 0 13); do
    env $MAIN0 PRIOR_NET=$P1 PRIOR_MCTS_FIXED=1 GATE_ACT=$ACT GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python boss_prior_gate.py $((1007000013 + ACT*10000 + w*31)) $NS $OUT >> $OUT.log 2>/dev/null &
  done; wait
done
python3 boss_prior_report.py sim_logs/boss_mfix_a2 sim_logs/boss_mfix_a3 | tee sim_logs/GATE_mfix.txt
B=$(tail -1 sim_logs/GATE_mfix.txt | awk '{print $2}'); [ "$B" = base ] && exit 0
D=3; [ "$B" = mcts0 ] && D=40
X="HONEST=1 HONEST_CPP=1 HONEST_K=64 $MAIN0 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99 HONEST_MCTS_BOSS=200 HONEST_MCTS_LEAF_K=4 HONEST_MCTS_ROOTSEL=1 HONEST_MCTS_TOPK=1 HONEST_MCTS_ROOT_EQUAL=1 HONEST_MCTS_NOPOT_DEEP=1 HONEST_MCTS_DEPTH=$D TRACE=1"
SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_mfix_d$D 500 7200 "$X" "stacked mainline + debugged MCTS (depth $D) in boss fights, eval500"
python3 ledger.py ingest > /dev/null; python3 ledger.py compare eval500_rl15_main eval500_mfix_d$D | sed -n 1,8p | tee -a sim_logs/GATE_mfix.txt
