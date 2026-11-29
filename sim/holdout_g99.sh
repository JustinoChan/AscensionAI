#!/bin/bash
# holdout-150 of the round 11 mainline + boss gamma 0.99 (1000-seed eval: 490 vs 466, p=0.14), paired with the round 11
# holdout baseline (76/150), for more evidence on the boss horizon setting.
cd "$HOME/sts"
P1=nets/exi1/rollout.npz
POL=nets/rl11/pol_gate.npz ARM=holdout_rl11_g99 EXTRA_ENV="MACRO_MAPFEAT=1 POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99" ./holdout_pol.sh
python3 ledger.py compare holdout_rl11_main holdout_rl11_g99 | sed -n 3,6p | tee sim_logs/HOLDOUT_g99.txt
