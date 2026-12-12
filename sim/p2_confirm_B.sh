#!/bin/bash
# P2 confirm test arm B (sim_logs/PREREG_p2_confirm.txt): pause p1d, play the 1000 pre-registered seeds, resume p1d.
cd "$HOME/sts"
touch nets/p1d/STOP; kill $(pgrep -f "p1_ppo.py nets/p1d"); sleep 60
echo "[$(date '+%F %T')] arm B start" >> nets/p2/p2conf_B.log
nice -n 5 .venv_train/bin/python p2_search.py nets/p2/eval500_net_ckpt_it3300.pt 70003 1000 1000099 --K 8 --M 4 --pv 10 --c 5 --G 32 --out nets/p2/p2conf_B.jsonl >> nets/p2/p2conf_B.log 2>&1
echo "[$(date '+%F %T')] arm B done rc=$?" >> nets/p2/p2conf_B.log
rm -f nets/p1d/STOP; sleep 700
env OUT=nets/p1d INIT=nets/p1bc2/bc_final_it9000.pt EXTRA="--lr 3e-5 --kl_bc 0.2 --vf_warmup 30 --tok_budget 60000" setsid -f nohup ./p1_run.sh > /dev/null 2>&1 < /dev/null
sleep 5; env OUT=nets/p1d setsid -f nohup ./p1_watch.sh > /dev/null 2>&1 < /dev/null
env OUT=nets/p1d setsid -f nohup ./p1_keep.sh > /dev/null 2>&1 < /dev/null
echo "[$(date '+%F %T')] p1d resumed" >> nets/p2/p2conf_B.log
