#!/bin/bash
# P2 dev check (relaunch after the --roll_cap arg bug): potion-priced K=4/M=4 then K=8/M=4, first 200 p1-dev seeds,
# p1d it600 net. Then resumes p1d with a smaller PPO token budget (60k; 120k spilled GPU memory at ~100 tokens/state).
cd "$HOME/sts"; N=nets/p2/net_ckpt_it600.pt
for K in 4 8; do
  nice -n 5 .venv_train/bin/python p2_search.py $N 2100000017 200 4339 --K $K --M 4 --pv 10 --G 32 --out nets/p2/dev200_K${K}_pv10.jsonl >> nets/p2/check3.log 2>&1
done
rm -f nets/p1d/STOP
env OUT=nets/p1d INIT=nets/p1bc2/bc_final_it9000.pt EXTRA="--lr 3e-5 --kl_bc 0.2 --vf_warmup 30 --tok_budget 60000" setsid -f nohup ./p1_run.sh > /dev/null 2>&1 < /dev/null
sleep 5; env OUT=nets/p1d setsid -f nohup ./p1_watch.sh > /dev/null 2>&1 < /dev/null
env OUT=nets/p1d setsid -f nohup ./p1_keep.sh > /dev/null 2>&1 < /dev/null
echo "[$(date '+%F %T')] p1d resumed after P2 checks" >> nets/p2/check3.log
