#!/bin/bash
# POTION_VALUE re-tune under the stacked mainline (gamma 0.99): PV 15 and 20 vs PV 10 on the first 150 eval500 seeds
# (eval500_rl11_g99 has PV10 there); a value with more wins than PV10 on those seeds is extended to the full eval500 vs 237.
cd "$HOME/sts"
P1=nets/exi1/rollout.npz
E="HONEST=1 HONEST_CPP=1 HONEST_K=64 MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl11/pol_gate.npz HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99 TRACE=1"
for v in 15 20; do
  SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_g99_pv$v 150 7200 "$E POTION_VALUE=$v" "stacked mainline with POTION_VALUE=$v (first 150 eval500 seeds)"
done
python3 ledger.py ingest > /dev/null
BEST=$(python3 - <<'PY'
import sqlite3
c = sqlite3.connect("sim_logs/results.db"); base = dict(c.execute("select seed, win from seeds where run='eval500_rl11_g99'").fetchall())
best, bd = 10, 0
for v in (15, 20):
    rows = dict(c.execute("select seed, win from seeds where run=?", ("eval500_g99_pv%d" % v,)).fetchall())
    w = sum(rows.values()); b = sum(base[s] for s in rows)
    print("PV=%d: %d wins vs PV10 %d on the same %d seeds" % (v, w, b, len(rows)))
    if w - b > bd:
        best, bd = v, w - b
print(best)
PY
)
echo "$BEST" | tee sim_logs/PV_SWEEP_G99.txt
V=$(echo "$BEST" | tail -1); [ "$V" = 10 ] && exit 0
SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_g99_pv$V 500 7200 "$E POTION_VALUE=$V" "stacked mainline with POTION_VALUE=$V, full eval500"
python3 ledger.py ingest > /dev/null; python3 ledger.py compare eval500_rl11_g99 eval500_g99_pv$V | sed -n 1,8p | tee -a sim_logs/PV_SWEEP_G99.txt
