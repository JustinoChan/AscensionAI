#!/bin/bash
# Next #3, round 2: continue act-level paired deck RL from round 1's latest policy (nets/rla1/pol_latest.npz), 36 more
# iterations (Act 2 / Act 3 alternating, 32 starts x 4 members, K=16, fresh seeds), validation every 6; eval500 gate vs 257.
cd "$HOME/sts"
P1=nets/exi1/rollout.npz
export MACRO_MAPFEAT=1 POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99
mkdir -p nets/rla2; [ -f nets/rla2/pol_bc.npz ] || cp nets/rla1/pol_latest.npz nets/rla2/pol_bc.npz
RL_OUT=nets/rla2 RL_TMP=sim_logs/rla2 RL_PROG=sim_logs/honest/rl_act2 RL_COMBAT_K=16 RL_WORKERS=14 RL_LR=3e-5 RL_EVAL_EVERY=6 \
  RLA_STARTS=32 RLA_M=4 RLA_ACTS=2,3 RLA_SEED0=903000101 RLA_TIMEOUT=3600 nice -n 5 .venv_train/bin/python rl_act_train.py ${ITERS:-36} >> nets/rla2/rl.log 2>&1
NETDIR=nets/rla2 ARM=eval500_rla2_main OUTF=sim_logs/GATE_rla2_eval500.txt EXTRA_ENV="MACRO_MAPFEAT=1 POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99" ./rl_gate.sh
python3 ledger.py compare eval500_rl15_main eval500_rla2_main | sed -n 1,8p | tee -a sim_logs/GATE_rla2_eval500.txt
