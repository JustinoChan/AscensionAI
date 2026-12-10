#!/bin/bash
cd "$HOME/sts"; mkdir -p nets/w2
W_CACHE=sim_logs/w_cache.npz nice -n 19 .venv_train/bin/python w_train2.py nets/w2/w.npz sim_logs/rl11 sim_logs/rl12 sim_logs/rl13 sim_logs/rl14 sim_logs/rl15 sim_logs/rl16 sim_logs/rl17 > nets/w2/train.log 2>&1
