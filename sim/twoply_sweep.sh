#!/bin/bash
# Bigger 2-ply boss search settings (all with boss gamma 0.99): (4,16,3) [passed gate] vs (8,16,3) vs (4,32,5), fresh
# held-out A2+A3 bosses, identical starts. PASS (p<0.25 vs (4,16,3)) -> eval500 vs the 2-ply eval500 (eval500_rl11_twog).
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl11/pol_gate.npz POTION_VALUE=10"
for ACT in 2 3; do
  OUT=sim_logs/boss_2plysw_a$ACT; NS=$([ $ACT = 2 ] && echo 10 || echo 14)
  for w in $(seq 0 13); do
    env $MAIN PRIOR_NET=$P1 PRIOR_2PLY_SWEEP=1 GATE_ACT=$ACT GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python boss_prior_gate.py $((999998013 + ACT*10000 + w*31)) $NS $OUT >> $OUT.log 2>/dev/null &
  done; wait
done
python3 boss_prior_report.py sim_logs/boss_2plysw_a2 sim_logs/boss_2plysw_a3 | tee sim_logs/GATE_2plysw.txt
B=$(tail -1 sim_logs/GATE_2plysw.txt | awk '{print $2}'); [ "$B" = base ] && exit 0
case $B in w8) T=8,16,3;; top5) T=4,32,5;; esac
X="HONEST=1 HONEST_CPP=1 HONEST_K=64 HONEST_2PLY_BOSS=$T HONEST_GAMMA_BOSS=0.99 $MAIN HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 TRACE=1"
SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_rl11_2ply_$B 500 7200 "$X" "round 11 mainline + 2-ply boss ($T) + gamma 0.99, eval500"
python3 ledger.py ingest > /dev/null
{ python3 ledger.py compare eval500_rl11_twog eval500_rl11_2ply_$B | sed -n 1,8p; python3 ledger.py compare eval500_rl11_main eval500_rl11_2ply_$B | sed -n 3,6p; } | tee -a sim_logs/GATE_2plysw.txt
