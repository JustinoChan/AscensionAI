#!/bin/bash
# Plan item 1 (docs/experiments/next_directions_2026-12-10.md), round 1: deck RL with paired WHOLE-RUN returns from rl15
# (rl_act_train2.py + act_worker2.py): 12 iterations cycling Acts 1/2/3, 32 starts x 4 members (greedy before the act,
# sampled in it, greedy to the run end; reward win + floor/50; credit only that act's decisions), K=16 training combat,
# 100-game validation every 4 iterations; then the usual eval500 gate (rl_gate.sh) vs the confirmed mainline's 257.
cd "$HOME/sts"
P1=nets/exi1/rollout.npz
export MACRO_MAPFEAT=1 POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99
mkdir -p nets/rlp1; [ -f nets/rlp1/pol_bc.npz ] || cp nets/rl15/pol_gate.npz nets/rlp1/pol_bc.npz
RL_OUT=nets/rlp1 RL_TMP=sim_logs/rlp1 RL_PROG=sim_logs/honest/rl_pair1 RL_COMBAT_K=16 RL_WORKERS=14 RL_LR=3e-5 RL_EVAL_EVERY=4 \
  RLA_STARTS=32 RLA_M=4 RLA_ACTS=1,2,3 RLA_SEED0=904000101 RLA_TIMEOUT=7200 nice -n 5 .venv_train/bin/python rl_act_train2.py ${ITERS:-12} >> nets/rlp1/rl.log 2>&1
NETDIR=nets/rlp1 ARM=eval500_rlp1_main OUTF=sim_logs/GATE_rlp1_eval500.txt EXTRA_ENV="MACRO_MAPFEAT=1 POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99" ./rl_gate.sh
python3 ledger.py compare eval500_rl15_main eval500_rlp1_main | sed -n 1,8p | tee -a sim_logs/GATE_rlp1_eval500.txt
