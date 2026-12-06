#!/bin/bash
# Sunday filler: eval500 vs the stacked mainline (rl15, 257) for each continuation-gate PASS (BEST != base) among exi6
# (GATE_cont_exi6) and gamma 0.99 in all fights (GATE_cont_gall); nothing to do otherwise (the backfill runs). Each eval500
# ~5 h; capped so it ends before Monday 07:30.
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; BASE="HONEST=1 HONEST_CPP=1 HONEST_K=64 MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl15/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_C=5 HONEST_GAMMA_BOSS=0.99 TRACE=1"
left() { echo $(( $(date -d "2026-12-07 07:30" +%s) - $(date +%s) )); }
run() {  # ARM ENV DESC
  L=$(left); [ "$L" -gt 18000 ] || { echo "no time for $1 before Monday ($L s)"; return; }
  SEED0=40009 SEEDSTEP=1000003 PAR=14 timeout $L ./run_honest.sh $1 500 7200 "$2" "$3"
  python3 ledger.py ingest > /dev/null; python3 ledger.py compare eval500_rl15_main $1 | sed -n 1,8p | tee -a sim_logs/SUNDAY_EVAL.txt
}
[ "$(tail -1 sim_logs/GATE_cont_exi6.txt 2>/dev/null | awk '{print $2}')" = new ] && \
  run eval500_rl15_exi6 "$BASE HONEST_ROOT_NET=nets/exi6/rollout.npz HONEST_ROLLOUT_NET=nets/exi6/rollout.npz" "stacked mainline with exi6 combat net, eval500"
[ "$(tail -1 sim_logs/GATE_cont_gall.txt 2>/dev/null | awk '{print $2}')" = gall ] && \
  run eval500_rl15_gall "$BASE HONEST_ROOT_NET=$P1 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_ELITE=0.99 HONEST_GAMMA_HALL=0.99" "stacked mainline with gamma 0.99 in all fights, eval500"
echo "sunday eval done $(date)" | tee -a sim_logs/SUNDAY_EVAL.txt
