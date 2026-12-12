#!/bin/bash
# P2 first full-run comparison vs the mainline: at 03:00 pause p1d, freeze its latest numbered checkpoint (rule fixed in
# advance, not picked by dev score), play eval500 seeds (40009 + i*1000003) with potion-priced K=8/M=4 search, then resume p1d.
cd "$HOME/sts"
while [ "$(date +%H)" != "03" ]; do sleep 60; done
touch nets/p1d/STOP; kill $(pgrep -f "p1_ppo.py nets/p1d"); sleep 60
C=$(ls nets/p1d/ckpt_it*.pt | sort -V | tail -1); cp $C nets/p2/eval500_net_$(basename $C)
echo "[$(date '+%F %T')] eval500 K8 pv10 with $C" >> nets/p2/eval500.log
nice -n 5 .venv_train/bin/python p2_search.py nets/p2/eval500_net_$(basename $C) 40009 500 1000003 --K 8 --M 4 --pv 10 --G 32 --out nets/p2/eval500_K8_pv10.jsonl >> nets/p2/eval500.log 2>&1
rm -f nets/p1d/STOP; sleep 700     # let the old watcher / keeper see STOP and exit before relaunching
env OUT=nets/p1d INIT=nets/p1bc2/bc_final_it9000.pt EXTRA="--lr 3e-5 --kl_bc 0.2 --vf_warmup 30 --tok_budget 60000" setsid -f nohup ./p1_run.sh > /dev/null 2>&1 < /dev/null
sleep 5; env OUT=nets/p1d setsid -f nohup ./p1_watch.sh > /dev/null 2>&1 < /dev/null
env OUT=nets/p1d setsid -f nohup ./p1_keep.sh > /dev/null 2>&1 < /dev/null
echo "[$(date '+%F %T')] p1d resumed" >> nets/p2/eval500.log
