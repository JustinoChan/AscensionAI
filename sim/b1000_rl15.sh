#!/bin/bash
# Round 15 (deck PPO under the stacked gamma 0.99 mainline) on eval500b, for the 1000-seed paired comparison vs the stacked
# mainline (eval500_rl11_g99 237 + eval500b_rl11_g99 253 = 490/1000). Skipped if round 15's eval500 < 237.
cd "$HOME/sts"
W=$(python3 -c "import sqlite3;r=sqlite3.connect('sim_logs/results.db').execute(\"select count(*),sum(win) from seeds where run='eval500_rl15_main'\").fetchone();print(r[1] if r[0]==500 else -1)")
[ "$W" -ge 237 ] || { echo "round 15 eval500 $W < 237: no eval500b" | tee sim_logs/B1000_rl15.txt; exit 0; }
P1=nets/exi1/rollout.npz
SEED0=60013 SEEDSTEP=1000033 PAR=14 ./run_honest.sh eval500b_rl15_main 500 7200 "HONEST=1 HONEST_CPP=1 HONEST_K=64 MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl15/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99 TRACE=1" "round 15 + stacked mainline combat, eval500b"
python3 ledger.py ingest > /dev/null
{ python3 ledger.py compare eval500b_rl11_g99 eval500b_rl15_main | sed -n 3,6p; python3 b1000.py rl11_g99 rl15_main; } | tee sim_logs/B1000_rl15.txt
