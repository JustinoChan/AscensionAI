#!/bin/bash
# After Monday's weekly check: p1e fork (~12 h; kl_bc 0.05 to the BC net, entropy 0.005) from the latest p1d checkpoint,
# then ExIt (nets/p1x, exit_p 0.15) from whichever of p1d / p1e has the better mean of its last 3 dev evals.
cd "$HOME/sts"; LOG=nets/p1_chain.log; BC=nets/p1bc2/bc_final_it9000.pt
COMMON="--lr 3e-5 --vf_warmup 0 --tok_budget 60000 --ref $BC"
# wait for the weekly check RESULT (the QUEUED marker alone fired too early on 2026-12-14) and for p1d to be resumed by it
while [ ! -f sim_logs/weekly/RESULT_2026-12-14.txt ] || pgrep -f weekly_check_p2.sh > /dev/null || ! pgrep -f "p1_ppo.py nets/p1d" > /dev/null; do sleep 300; done
echo "[$(date '+%F %T')] weekly check finished; forking p1e" >> $LOG
./p1d_pause.sh
C=$(ls nets/p1d/ckpt_it*.pt | sort -V | tail -1); mkdir -p nets/p1e2; cp $C nets/p1e2/init_from_$(basename $C)
echo "[$(date '+%F %T')] p1e init = $C" >> $LOG
env OUT=nets/p1e2 INIT=nets/p1e2/init_from_$(basename $C) EXTRA="$COMMON --kl_bc 0.05 --ent 0.005" setsid -f nohup ./p1_run.sh > /dev/null 2>&1 < /dev/null
sleep 5; env OUT=nets/p1e2 setsid -f nohup ./p1_watch.sh > /dev/null 2>&1 < /dev/null; env OUT=nets/p1e2 setsid -f nohup ./p1_keep.sh > /dev/null 2>&1 < /dev/null
sleep 43200
mean3() { python3 -c "
import json,sys
R=[]
for l in open('$1/evals.jsonl'):
    try: e=json.loads(l)['eval']; R.append(e['wins'])
    except Exception: pass
print(sum(R[-3:])/max(1,len(R[-3:])))"; }
MD=$(mean3 nets/p1d); ME=$(mean3 nets/p1e2)
touch nets/p1e2/STOP; P=$(pgrep -f "p1_ppo.py nets/p1e2"); [ -n "$P" ] && kill $P; sleep 60
if python3 -c "import sys; sys.exit(0 if $ME > $MD else 1)"; then SRC=nets/p1e2; X="--kl_bc 0.05 --ent 0.005"; else SRC=nets/p1d; X="--kl_bc 0.2 --ent 0.01"; fi
C=$(ls $SRC/ckpt_it*.pt | sort -V | tail -1); mkdir -p nets/p1x; cp $C nets/p1x/init_from_$(basename $SRC)_$(basename $C)
echo "[$(date '+%F %T')] mean of last 3 dev evals: p1d $MD, p1e $ME -> ExIt from $C" >> $LOG
env OUT=nets/p1x INIT=nets/p1x/init_from_$(basename $SRC)_$(basename $C) EXTRA="$COMMON $X --exit_p 0.15 --exit_max 64" setsid -f nohup ./p1_run.sh > /dev/null 2>&1 < /dev/null
sleep 5; env OUT=nets/p1x setsid -f nohup ./p1_watch.sh > /dev/null 2>&1 < /dev/null; env OUT=nets/p1x setsid -f nohup ./p1_keep.sh > /dev/null 2>&1 < /dev/null
echo "[$(date '+%F %T')] ExIt started (nets/p1x)" >> $LOG
