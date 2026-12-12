#!/bin/bash
# P2 first dev check: one fixed p1d checkpoint, first 200 p1-dev seeds, greedy vs honest K=4/M=4 vs K=8/M=6 search.
cd "$HOME/sts"; N=nets/p2/net_ckpt_it600.pt
for cfg in "0 6" "4 4" "8 6"; do set -- $cfg
  nice -n 5 .venv_train/bin/python p2_search.py $N 2100000017 200 4339 --K $1 --M $2 --G 32 --out nets/p2/dev200_K$1.jsonl >> nets/p2/check.log 2>&1
done
