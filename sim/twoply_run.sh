#!/bin/bash
# 2-ply root search in BOSS fights only (HONEST_2PLY_BOSS=4,16,3: top-3 1-ply candidates re-scored by r(a) + g*max_b Q(b)
# over 4 sampled worlds, 16 sampled worlds per b), with and without boss gamma 0.99, vs the 1-ply mainline, on fresh
# held-out A2+A3 bosses with identical starts. PASS (p<0.25) -> eval500 vs round 11 (232) -> if >=232, eval500b (1000 seeds).
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl11/pol_gate.npz POTION_VALUE=10"
for ACT in 2 3; do
  OUT=sim_logs/boss_2ply_a$ACT; NS=$([ $ACT = 2 ] && echo 10 || echo 14)
  for w in $(seq 0 13); do
    env $MAIN PRIOR_NET=$P1 PRIOR_2PLY=1 GATE_ACT=$ACT GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python boss_prior_gate.py $((999997013 + ACT*10000 + w*31)) $NS $OUT >> $OUT.log 2>/dev/null &
  done; wait
done
python3 boss_prior_report.py sim_logs/boss_2ply_a2 sim_logs/boss_2ply_a3 | tee sim_logs/GATE_2ply.txt
B=$(tail -1 sim_logs/GATE_2ply.txt | awk '{print $2}'); [ "$B" = base ] && exit 0
TX="HONEST_2PLY_BOSS=4,16,3"; [ "$B" = twog ] && TX="$TX HONEST_GAMMA_BOSS=0.99"
X="HONEST=1 HONEST_CPP=1 HONEST_K=64 $TX $MAIN HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 TRACE=1"
SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_rl11_$B 500 7200 "$X" "round 11 mainline + 2-ply boss search ($B), eval500"
python3 ledger.py ingest > /dev/null; python3 ledger.py compare eval500_rl11_main eval500_rl11_$B | sed -n 1,8p | tee -a sim_logs/GATE_2ply.txt
W=$(python3 -c "import sqlite3;print(sqlite3.connect('sim_logs/results.db').execute(\"select sum(win) from seeds where run='eval500_rl11_$B'\").fetchone()[0] or 0)")
[ "$W" -ge 232 ] || exit 0
SEED0=60013 SEEDSTEP=1000033 PAR=14 ./run_honest.sh eval500b_rl11_$B 500 7200 "$X" "round 11 mainline + 2-ply boss search ($B), eval500b"
python3 ledger.py ingest > /dev/null; python3 b1000.py rl11_main rl11_$B | tee -a sim_logs/GATE_2ply.txt
