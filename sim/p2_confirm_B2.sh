#!/bin/bash
# P2 confirm test arm B after the 2026-12-12 restart (sim_logs/PREREG_p2_confirm.txt): wait until arm A (job 192) is
# done so B has the CPU to itself, re-run B from seed 0 with incremental per-seed results, then resume p1d.
cd "$HOME/sts"
while python3 jobq.py list | grep -q "^192 *running\|^192 *pending"; do sleep 60; done
echo "[$(date '+%F %T')] arm B restart from seed 0 (after reboot)" >> nets/p2/p2conf_B.log
nice -n 5 .venv_train/bin/python p2_search.py nets/p2/eval500_net_ckpt_it3300.pt 70003 1000 1000099 --K 8 --M 4 --pv 10 --c 5 --G 32 --out nets/p2/p2conf_B.jsonl >> nets/p2/p2conf_B.log 2>&1
echo "[$(date '+%F %T')] arm B finished rc=$? lines=$(wc -l < nets/p2/p2conf_B.jsonl)" >> nets/p2/p2conf_B.log
[ "$(wc -l < nets/p2/p2conf_B.jsonl)" -ge 1000 ] || exit 1
rm -f nets/p1d/STOP
env OUT=nets/p1d INIT=nets/p1bc2/bc_final_it9000.pt EXTRA="--lr 3e-5 --kl_bc 0.2 --vf_warmup 30 --tok_budget 60000" setsid -f nohup ./p1_run.sh > /dev/null 2>&1 < /dev/null
sleep 5; env OUT=nets/p1d setsid -f nohup ./p1_watch.sh > /dev/null 2>&1 < /dev/null
env OUT=nets/p1d setsid -f nohup ./p1_keep.sh > /dev/null 2>&1 < /dev/null
echo "[$(date '+%F %T')] p1d resumed" >> nets/p2/p2conf_B.log
