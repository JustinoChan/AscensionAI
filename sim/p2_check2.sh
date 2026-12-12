#!/bin/bash
# P2 dev check, potion-priced (PV 10 per potion used in a copy): K=4/M=4 then K=8/M=4 on the first 200 p1-dev seeds,
# same p1d it600 net (greedy baseline already done: 47/200). Then resumes p1d self-play.
cd "$HOME/sts"; N=nets/p2/net_ckpt_it600.pt
for K in 4 8; do
  nice -n 5 .venv_train/bin/python p2_search.py $N 2100000017 200 4339 --K $K --M 4 --pv 10 --G 32 --out nets/p2/dev200_K${K}_pv10.jsonl >> nets/p2/check2.log 2>&1
done
rm -f nets/p1d/STOP
env OUT=nets/p1d INIT=nets/p1bc2/bc_final_it9000.pt EXTRA="--lr 3e-5 --kl_bc 0.2 --vf_warmup 30" setsid -f nohup ./p1_run.sh > /dev/null 2>&1 < /dev/null
sleep 5; env OUT=nets/p1d setsid -f nohup ./p1_watch.sh > /dev/null 2>&1 < /dev/null
env OUT=nets/p1d setsid -f nohup ./p1_keep.sh > /dev/null 2>&1 < /dev/null
echo "[$(date '+%F %T')] p1d resumed after P2 checks" >> nets/p2/check2.log
