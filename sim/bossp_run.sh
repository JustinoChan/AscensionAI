#!/bin/bash
# Next direction #2 (docs/experiments/next_directions_2026-12-06.md): boss-specific RL prior.
# (1) PPO (group-relative advantage) on honest determinized Act 2/3 boss starts drawn from STACKED mainline runs, policy
#     warm-started from exi1, carry-over-aware reward (win + HP left/max + 0.1 x potions left; loss: 0.5 x enemy HP removed),
#     40 iterations x 28 starts x 16 episodes (boss_rl_train2.py; validation on fixed held-out starts every 10 it).
# (2) Continuation gate from the Act 2 boss (140 fresh seeds): the trained net as the ROOT PRIOR in boss fights only
#     (HONEST_BOSS_PRIOR; play-outs stay exi1) vs the stacked mainline (exi1 prior). PASS -> eval500 vs 257.
cd "$HOME/sts"
N=nets/bossp1; mkdir -p $N
BOSS_OUT=$N BOSS_TMP=sim_logs/bossp1 BOSS_WORKERS=14 BOSS_SEEDS_PER=2 BOSS_EPS=16 BOSS_VAL_EVERY=10 BOSS_VAL_N=56 BOSS_LR=3e-5 \
  BOSS_SEED0=1014000019 BOSS_INIT=nets/exi1/rollout.npz BOSS_POT_W=0.1 \
  nice -n 5 .venv_train/bin/python boss_rl_train2.py ${ITERS:-40} >> $N/train.log 2>&1
BEST=$(python3 - <<'PY'
import json
h = json.load(open("nets/bossp1/history.json")); V = [v for v in h["val"] if v.get("mean_R") is not None]
b = max(V, key=lambda v: v["mean_R"]); print("nets/bossp1/val_%s.npz" % b["tag"] if b["tag"] != "init" else "")
PY
)
echo "best validation checkpoint: ${BEST:-none (init best)}" | tee sim_logs/GATE_cont_bossp.txt
[ -n "$BEST" ] || exit 0
P1=nets/exi1/rollout.npz; MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl15/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99"
OUT=sim_logs/cont_bossp
for w in $(seq 0 13); do
  env $MAIN PRIOR_NET=$P1 PRIOR_BOSSP=$BEST CONT_FROM_ACT=2 GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python cont_gate.py $((1015000013 + w*31)) 10 $OUT >> $OUT.log 2>/dev/null &
done; wait
python3 cont_report.py $OUT | tee -a sim_logs/GATE_cont_bossp.txt
[ "$(grep '^BEST' sim_logs/GATE_cont_bossp.txt | awk '{print $2}')" = bossp ] || exit 0
SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_rl15_bossp 500 7200 "HONEST=1 HONEST_CPP=1 HONEST_K=64 $MAIN HONEST_BOSS_PRIOR=$BEST TRACE=1" "stacked mainline + boss-specific RL prior, eval500"
python3 ledger.py ingest > /dev/null; python3 ledger.py compare eval500_rl15_main eval500_rl15_bossp | sed -n 1,8p | tee -a sim_logs/GATE_cont_bossp.txt
