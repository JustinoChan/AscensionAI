#!/bin/bash
# Boss potion value under the stacked mainline (EXPERT_BOSS_PV, existing flag): PV x0 at the Act 3 (final) boss, and
# x0.5 at Act 2 + x0 at Act 3, vs the mainline (PV10 everywhere), fresh held-out A2+A3 bosses, identical starts.
# PASS (p<0.25) -> eval500 vs the stacked mainline (237).
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; MAIN0="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl11/pol_gate.npz POTION_VALUE=10"
for ACT in 2 3; do
  OUT=sim_logs/boss_pvb_a$ACT; NS=$([ $ACT = 2 ] && echo 10 || echo 14)
  for w in $(seq 0 13); do
    env $MAIN0 PRIOR_NET=$P1 PRIOR_PVBOSS=1 GATE_ACT=$ACT GATE_SEEDSTEP=434 nice -n 5 .venv/bin/python boss_prior_gate.py $((1006000013 + ACT*10000 + w*31)) $NS $OUT >> $OUT.log 2>/dev/null &
  done; wait
done
python3 boss_prior_report.py sim_logs/boss_pvb_a2 sim_logs/boss_pvb_a3 | tee sim_logs/GATE_pvboss.txt
B=$(tail -1 sim_logs/GATE_pvboss.txt | awk '{print $2}'); [ "$B" = base ] && exit 0
case $B in pv3z) PX="EXPERT_BOSS_PV=1,0";; pv23) PX="EXPERT_BOSS_PV=0.5,0";; esac
X="HONEST=1 HONEST_CPP=1 HONEST_K=64 $MAIN0 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99 $PX TRACE=1"
SEED0=40009 SEEDSTEP=1000003 PAR=14 ./run_honest.sh eval500_rl11g_$B 500 7200 "$X" "stacked mainline + boss potion value $B, eval500"
python3 ledger.py ingest > /dev/null; python3 ledger.py compare eval500_rl11_g99 eval500_rl11g_$B | sed -n 1,8p | tee -a sim_logs/GATE_pvboss.txt
