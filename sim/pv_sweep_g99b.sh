#!/bin/bash
# POTION_VALUE re-tune under the stacked mainline (gamma 0.99), unbiased version: SCREEN PV 15 and 20 on the holdout-150
# seeds (20011 + i*104729; baseline holdout_rl11_g99 = PV10, 74/150), which are not part of the final comparison; then run
# the screening winner (if it beats PV10 there) on the full eval500 vs the stacked mainline (eval500_rl11_g99, 237).
cd "$HOME/sts"
P1=nets/exi1/rollout.npz
X="MACRO_MAPFEAT=1 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99"
for v in 15 20; do
  POL=nets/rl11/pol_gate.npz ARM=holdout_g99_pv$v EXTRA_ENV="$X POTION_VALUE=$v" ./holdout_pol.sh
done
python3 ledger.py ingest > /dev/null
BEST=$(python3 - <<'PY'
import sqlite3
c = sqlite3.connect("sim_logs/results.db"); base = dict(c.execute("select seed, win from seeds where run='holdout_rl11_g99'").fetchall())
best, bd = 10, 0
for v in (15, 20):
    rows = dict(c.execute("select seed, win from seeds where run=?", ("holdout_g99_pv%d" % v,)).fetchall())
    w = sum(rows.values()); b = sum(base[s] for s in rows)
    print("screen (holdout-150) PV=%d: %d wins vs PV10 %d on %d seeds" % (v, w, b, len(rows)))
    if w - b > bd:
        best, bd = v, w - b
print(best)
PY
)
echo "$BEST" | tee sim_logs/PV_SWEEP_G99.txt
V=$(echo "$BEST" | tail -1); [ "$V" = 10 ] && exit 0
SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_g99_pv$V 500 7200 "HONEST=1 HONEST_CPP=1 HONEST_K=64 MACRO_POLICY=nets/rl11/pol_gate.npz $X POTION_VALUE=$V TRACE=1" "stacked mainline with POTION_VALUE=$V (screened on holdout), full eval500"
python3 ledger.py ingest > /dev/null; python3 ledger.py compare eval500_rl11_g99 eval500_g99_pv$V | sed -n 1,8p | tee -a sim_logs/PV_SWEEP_G99.txt
