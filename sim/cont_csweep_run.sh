#!/bin/bash
# Root-prior weight c re-check with the right filter: c was tuned on boss-only gates (flat 3/5/10), but it acts in EVERY fight.
# Continuation gate from Act 2 entry, 280 fresh seeds, stacked mainline (c=5) vs c=3 vs c=10. Compute-neutral.
# PASS (p<0.25) -> eval500 vs 257.
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl15/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99"
OUT=sim_logs/cont_csweep
for w in $(seq 0 13); do
  env $MAIN PRIOR_NET=$P1 PRIOR_CSWEEPG=1 CONT_FROM_ACT=2 CONT_FROM_ROOM=ANY GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python cont_gate.py $((1017000013 + w*31)) 20 $OUT >> $OUT.log 2>/dev/null &
done; wait
python3 cont_report.py $OUT | sed 's/reached the Act 2 boss/reached Act 2/' | tee sim_logs/GATE_cont_csweep.txt
B=$(grep '^BEST' sim_logs/GATE_cont_csweep.txt | awk '{print $2}'); [ "$B" = base ] && exit 0
C=3; [ "$B" = c10roll ] && C=10
SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_rl15_c$C 500 7200 "HONEST=1 HONEST_CPP=1 HONEST_K=64 $(echo $MAIN | sed "s/HONEST_ROOT_C=5/HONEST_ROOT_C=$C/") TRACE=1" "stacked mainline with root prior c=$C, eval500"
python3 ledger.py ingest > /dev/null; python3 ledger.py compare eval500_rl15_main eval500_rl15_c$C | sed -n 1,8p | tee -a sim_logs/GATE_cont_csweep.txt
