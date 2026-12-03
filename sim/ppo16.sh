#!/bin/bash
# Round 16: continue the deck loop from the current mainline deck policy (round 15 if adopted, else round 11) under the
# stacked mainline combat (exi1 prior + play-outs + PV10 + boss gamma 0.99), K=16 training combat, critic warm, 50 it,
# per-game timeout 1800 s; eval500 gate vs the current mainline's eval500.
cd "$HOME/sts"
source MAINLINE.env
P1=nets/exi1/rollout.npz; SRC=$(dirname $MAINLINE_POLICY)
export MACRO_MAPFEAT=1 POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99
mkdir -p nets/rl16; [ -f nets/rl16/pol_bc.npz ] || cp $MAINLINE_POLICY nets/rl16/pol_bc.npz
[ -f nets/rl16/critic.pt ] || cp $SRC/critic.pt nets/rl16/critic.pt
echo "round 16 from $MAINLINE_POLICY, gate vs $MAINLINE_EVAL500" | tee nets/rl16/START.txt
RL_CRITIC=1 RL_OUT=nets/rl16 RL_PROG=sim_logs/honest/rl_macro16 RL_TMP=sim_logs/rl16 RL_SEED0=901600089 RL_COMBAT_K=16 RL_WORKERS=14 \
  RL_GAME_TIMEOUT=1800 RL_BOSS_BONUS=0.3 RL_LR=3e-5 RL_EVAL_EVERY=10 nice -n 5 .venv_train/bin/python rl_macro_train.py rl ${ITERS:-50} >> nets/rl16/rl.log 2>&1
NETDIR=nets/rl16 ARM=eval500_rl16_main OUTF=sim_logs/GATE_rl16_eval500.txt EXTRA_ENV="MACRO_MAPFEAT=1 POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99" ./rl_gate.sh
python3 ledger.py compare $MAINLINE_EVAL500 eval500_rl16_main | sed -n 1,8p | tee -a sim_logs/GATE_rl16_eval500.txt
