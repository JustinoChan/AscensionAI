#!/bin/bash
# Bridging step (2026-12-10): potions priced by the run-win value W (HONEST_W_NET) vs the flat POTION_VALUE=10 of the stack.
# W = best of nets/w1, nets/w2 by held-out log-loss. Continuation gate from Act 2 entry (CONT_FROM_ROOM=ANY), 280 fresh
# seeds (1019000013 + w*31 + i*434, logged in SEED_SETS.md). PASS (p<0.25) -> eval500 vs 257.
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl15/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99"
W=$(python3 - <<'PY'
import json
best = ("nets/w1/w.npz", 9.0)
for d in ("w1", "w2"):
    try:
        b = [json.loads(l) for l in open("nets/%s/train.log" % d) if l.startswith('{"best"')][-1]["best"]
        if b["logloss"] < best[1]: best = ("nets/%s/w.npz" % d, b["logloss"])
    except Exception: pass
print(best[0])
PY
)
echo "W net: $W" | tee sim_logs/GATE_cont_wpot.txt
OUT=sim_logs/cont_wpot
for w in $(seq 0 13); do
  env $MAIN PRIOR_NET=$P1 PRIOR_WPOT=$W CONT_FROM_ACT=2 CONT_FROM_ROOM=ANY GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python cont_gate_w.py $((1019000013 + w*31)) 20 $OUT >> $OUT.log 2>/dev/null &
done; wait
python3 cont_report.py $OUT | sed 's/reached the Act 2 boss/reached Act 2/' | tee -a sim_logs/GATE_cont_wpot.txt
B=$(grep '^BEST' sim_logs/GATE_cont_wpot.txt | awk '{print $2}'); [ "$B" = base ] && exit 0
SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_rl15_wpot 500 7200 "HONEST=1 HONEST_CPP=1 HONEST_K=64 $MAIN HONEST_W_NET=$W TRACE=1" "stacked mainline with W-priced potions, eval500"
python3 ledger.py ingest > /dev/null; python3 ledger.py compare eval500_rl15_main eval500_rl15_wpot | sed -n 1,8p | tee -a sim_logs/GATE_cont_wpot.txt
