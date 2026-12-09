#!/bin/bash
# REPLICATION on fresh seeds, judged ALONE (no pooling with the first k2s gate, which was +8 runs, p=0.38).
# Next direction #1 (docs/experiments/next_directions_2026-12-06.md): noise-aware 1-ply in ALL fights (K=32 first stage;
# when the top two root scores are within 1 standard error, +96 sampled worlds for the top 3) vs the stacked mainline
# (K=64 everywhere). Continuation gate from Act 2 entry, 280 fresh seeds, paired; per-fight time logged in the run logs.
# PASS (p<0.25) -> eval500 vs the stacked mainline (eval500_rl15_main, 257).
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl15/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99"
OUT=sim_logs/cont_k2s_b
for w in $(seq 0 13); do
  env $MAIN PRIOR_NET=$P1 PRIOR_K2S=1 CONT_FROM_ACT=2 CONT_FROM_ROOM=ANY GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python cont_gate.py $((1016000013 + w*31)) 20 $OUT >> $OUT.log 2>/dev/null &
done; wait
python3 cont_report.py $OUT | sed 's/reached the Act 2 boss/reached Act 2/' | tee sim_logs/GATE_cont_k2s_b.txt
python3 -c "
import json,glob
R=[json.load(open(f)) for f in glob.glob('$OUT/seed_*.json')]; R=[r for r in R if r.get('reached')]
for m in ('base','k2s'): print(m, 'mean secs/run %.0f' % (sum(r[m]['secs'] for r in R)/max(1,len(R))))" | tee -a sim_logs/GATE_cont_k2s_b.txt
[ "$(grep '^BEST' sim_logs/GATE_cont_k2s_b.txt | awk '{print $2}')" = k2s ] || exit 0
SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_rl15_k2s_b 500 7200 "HONEST=1 HONEST_CPP=1 HONEST_K=32 HONEST_K2STAGE=96,3,1.0 $MAIN TRACE=1" "stacked mainline + noise-aware 1-ply, eval500"
python3 ledger.py ingest > /dev/null; python3 ledger.py compare eval500_rl15_main eval500_rl15_k2s_b | sed -n 1,8p | tee -a sim_logs/GATE_cont_k2s_b.txt
