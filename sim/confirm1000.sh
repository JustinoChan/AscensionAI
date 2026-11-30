#!/bin/bash
# Pre-registered confirmatory test (sim_logs/PREREG_confirm.txt): mainline vs ONE candidate on 1000 fresh seeds.
cd "$HOME/sts"
P1=nets/exi1/rollout.npz; MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl11/pol_gate.npz POTION_VALUE=10 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1"
T=4,16,3
B=$(tail -1 sim_logs/GATE_2plysw.txt 2>/dev/null | awk '{print $2}')
case $B in w8) T=8,16,3;; top5) T=4,32,5;; esac
echo "candidate: HONEST_2PLY_BOSS=$T HONEST_GAMMA_BOSS=0.99 (sweep best: ${B:-none})" | tee sim_logs/CONFIRM1000.txt
SEED0=80021 SEEDSTEP=1000039 PAR=14 ./run_honest.sh confirm1000_main 1000 7200 "HONEST=1 HONEST_CPP=1 HONEST_K=64 $MAIN TRACE=1" "confirmatory: mainline, 1000 fresh seeds"
SEED0=80021 SEEDSTEP=1000039 PAR=14 ./run_honest.sh confirm1000_cand 1000 7200 "HONEST=1 HONEST_CPP=1 HONEST_K=64 HONEST_2PLY_BOSS=$T HONEST_GAMMA_BOSS=0.99 $MAIN TRACE=1" "confirmatory: 2-ply $T + boss gamma 0.99, 1000 fresh seeds"
python3 ledger.py ingest > /dev/null
python3 ledger.py compare confirm1000_main confirm1000_cand | sed -n 1,8p | tee -a sim_logs/CONFIRM1000.txt
