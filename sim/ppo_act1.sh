#!/bin/bash
# Next direction #3, round 1: deck RL with act-level PAIRED returns (rl_act_train.py; docs/experiments/next_directions_2026-12-06.md)
# from the confirmed mainline deck policy rl15 under the stacked combat. 12 iterations alternating Act 2 / Act 3, each
# 32 fresh starts x 4 paired members (greedy before the act, sampled during it, stop at the act's end), K=16 training combat,
# 100-game full-run validation every 4 iterations; then the usual eval500 gate (rl_gate.sh) vs the mainline's 257.
cd "$HOME/sts"
P1=nets/exi1/rollout.npz
export MACRO_MAPFEAT=1 POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99
mkdir -p nets/rla1; [ -f nets/rla1/pol_bc.npz ] || cp nets/rl15/pol_gate.npz nets/rla1/pol_bc.npz
RL_OUT=nets/rla1 RL_TMP=sim_logs/rla1 RL_PROG=sim_logs/honest/rl_act1 RL_COMBAT_K=16 RL_WORKERS=14 RL_LR=3e-5 RL_EVAL_EVERY=4 \
  RLA_STARTS=32 RLA_M=4 RLA_ACTS=2,3 RLA_SEED0=902000101 RLA_TIMEOUT=3600 nice -n 5 .venv_train/bin/python rl_act_train.py ${ITERS:-12} >> nets/rla1/rl.log 2>&1
NETDIR=nets/rla1 ARM=eval500_rla1_main OUTF=sim_logs/GATE_rla1_eval500.txt EXTRA_ENV="MACRO_MAPFEAT=1 POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99" ./rl_gate.sh
python3 ledger.py compare eval500_rl15_main eval500_rla1_main | sed -n 1,8p | tee -a sim_logs/GATE_rla1_eval500.txt
