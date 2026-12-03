#!/bin/bash
# Round 15: deck PPO from round 11 under the STACKED mainline combat (exi1 prior + play-outs + PV10 + boss gamma 0.99),
# K=16 training combat, critic warm from round 11, 50 iterations, per-game timeout 1800 s (stragglers stalled round 14);
# eval500 gate vs the stacked mainline (237).
cd "$HOME/sts"
P1=nets/exi1/rollout.npz
export MACRO_MAPFEAT=1 POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99
mkdir -p nets/rl15; [ -f nets/rl15/pol_bc.npz ] || cp nets/rl11/pol_gate.npz nets/rl15/pol_bc.npz
[ -f nets/rl15/critic.pt ] || cp nets/rl11/critic.pt nets/rl15/critic.pt
RL_CRITIC=1 RL_OUT=nets/rl15 RL_PROG=sim_logs/honest/rl_macro15 RL_TMP=sim_logs/rl15 RL_SEED0=901500083 RL_COMBAT_K=16 RL_WORKERS=14 \
  RL_GAME_TIMEOUT=1800 RL_BOSS_BONUS=0.3 RL_LR=3e-5 RL_EVAL_EVERY=10 nice -n 5 .venv_train/bin/python rl_macro_train.py rl ${ITERS:-50} >> nets/rl15/rl.log 2>&1
NETDIR=nets/rl15 ARM=eval500_rl15_main OUTF=sim_logs/GATE_rl15_eval500.txt EXTRA_ENV="MACRO_MAPFEAT=1 POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99" ./rl_gate.sh
python3 ledger.py compare eval500_rl11_g99 eval500_rl15_main | sed -n 1,8p | tee -a sim_logs/GATE_rl15_eval500.txt
