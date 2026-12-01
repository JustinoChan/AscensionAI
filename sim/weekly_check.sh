#!/bin/bash
# Weekly check (docs/experiments/ADOPTION_RULE.md): stacked mainline (B = MAINLINE.env) vs last confirmed (A =
# MAINLINE_CONFIRMED.env) on 1000 FRESH paired seeds. The seed formula and both configs are pre-registered to
# sim_logs/PREREG_weekly_<date>.txt BEFORE the run; the formula is new each week and checked unused.
#   ./weekly_check.sh YYYY-MM-DD
cd "$HOME/sts"
D=$1; T=$(echo $D | tr -d -)
A_POL=$(bash -c 'source MAINLINE_CONFIRMED.env; echo $MAINLINE_POLICY'); A_ENV=$(bash -c 'source MAINLINE_CONFIRMED.env; echo $MAINLINE_ENV')
B_POL=$(bash -c 'source MAINLINE.env; echo $MAINLINE_POLICY');           B_ENV=$(bash -c 'source MAINLINE.env; echo $MAINLINE_ENV')
read S0 ST <<< $(python3 - $T <<'PY'
import sqlite3, sys
c = sqlite3.connect("sim_logs/results.db"); t = int(sys.argv[1])
for k in range(100):
    s0, st = 90001 + (t % 100000) * 7 + k * 13, 1000081 + 2 * k
    seeds = [s0 + i * st for i in range(1000)]
    if c.execute("select count(*) from seeds where seed in (%s)" % ",".join(map(str, seeds))).fetchone()[0] == 0:
        print(s0, st); break
PY
)
P=sim_logs/PREREG_weekly_$D.txt
if [ ! -f $P ]; then
  { echo "WEEKLY CHECK $D (pre-registered $(date '+%F %T %Z'), before any run)"
    echo "seeds: seed_i = $S0 + i*$ST, i=0..999 (checked unused)"
    echo "A (last confirmed): MACRO_POLICY=$A_POL $A_ENV"
    echo "B (stacked mainline): MACRO_POLICY=$B_POL $B_ENV"
    echo "test: exact two-sided McNemar on these 1000 seeds only. B >= A in wins -> B becomes confirmed; B < A -> roll back the newest unconfirmed additions and re-gate."; } > $P
fi
S0=$(sed -n 2p $P | sed -E 's/.*= ([0-9]+) \+.*/\1/'); ST=$(sed -n 2p $P | sed -E 's/.*i\*([0-9]+),.*/\1/')
SEED0=$S0 SEEDSTEP=$ST PAR=14 ./run_honest.sh weekly${T}_A 1000 7200 "HONEST=1 HONEST_CPP=1 HONEST_K=64 MACRO_POLICY=$A_POL $A_ENV TRACE=1" "weekly check $D: A last confirmed"
SEED0=$S0 SEEDSTEP=$ST PAR=14 ./run_honest.sh weekly${T}_B 1000 7200 "HONEST=1 HONEST_CPP=1 HONEST_K=64 MACRO_POLICY=$B_POL $B_ENV TRACE=1" "weekly check $D: B stacked mainline"
python3 ledger.py ingest > /dev/null
python3 ledger.py compare weekly${T}_A weekly${T}_B | sed -n 1,8p | tee sim_logs/weekly/RESULT_$D.txt
