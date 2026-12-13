#!/bin/bash
# Resume p1d self-play (wrapper + dev-eval watcher + checkpoint keeper) unless it is already running.
cd "$HOME/sts"; pgrep -f "p1_ppo.py nets/p1d" > /dev/null && exit 0
rm -f nets/p1d/STOP
env OUT=nets/p1d INIT=nets/p1bc2/bc_final_it9000.pt EXTRA="--lr 3e-5 --kl_bc 0.2 --vf_warmup 30 --tok_budget 60000" setsid -f nohup ./p1_run.sh > /dev/null 2>&1 < /dev/null
sleep 5; env OUT=nets/p1d setsid -f nohup ./p1_watch.sh > /dev/null 2>&1 < /dev/null
env OUT=nets/p1d setsid -f nohup ./p1_keep.sh > /dev/null 2>&1 < /dev/null
