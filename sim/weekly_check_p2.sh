#!/bin/bash
# Weekly check (ADOPTION_RULE.md), P2 era (2026-12-13): A = last confirmed (MAINLINE_CONFIRMED.env; MAINLINE_KIND=p2 ->
# p2_search.py, otherwise the legacy run_honest pipeline) vs B = next stack = the latest p1d checkpoint (frozen copy) +
# the confirmed search args. 1000 fresh paired seeds, formula + arms pre-registered to sim_logs/PREREG_weekly_<date>.txt
# before any run. p1d is paused while the arms run and resumed afterwards.   ./weekly_check_p2.sh YYYY-MM-DD
cd "$HOME/sts"
D=$1; T=$(echo $D | tr -d -); P=sim_logs/PREREG_weekly_$D.txt; mkdir -p sim_logs/weekly
KIND=$(bash -c 'source MAINLINE_CONFIRMED.env; echo ${MAINLINE_KIND:-legacy}')
A_NET=$(bash -c 'source MAINLINE_CONFIRMED.env; echo $MAINLINE_P2_NET')
ARGS=$(bash -c 'source MAINLINE_CONFIRMED.env; echo ${MAINLINE_P2_ARGS:-"--K 8 --M 4 --pv 10 --c 5 --G 32"}')
A_POL=$(bash -c 'source MAINLINE_CONFIRMED.env; echo $MAINLINE_POLICY'); A_ENV=$(bash -c 'source MAINLINE_CONFIRMED.env; echo $MAINLINE_ENV')
if [ ! -f $P ]; then
  C=$(ls nets/p1d/ckpt_it*.pt | sort -V | tail -1); B_NET=nets/p2/weekly_${T}_net_$(basename $C); cp $C $B_NET
  read S0 ST <<< $(python3 - $T <<'PY'
import sqlite3, sys, glob, json
c = sqlite3.connect("sim_logs/results.db"); t = int(sys.argv[1])
used = set()
for f in glob.glob("nets/p2/*.jsonl"):
    for l in open(f):
        used.add(json.loads(l)["seed"])
for k in range(200):
    s0, st = 50021 + (t % 100000) * 11 + k * 19, 1000117 + 2 * k
    seeds = [s0 + i * st for i in range(1000)]
    if max(seeds) < 2_000_000_000 and not used & set(seeds) and \
       c.execute("select count(*) from seeds where seed in (%s)" % ",".join(map(str, seeds))).fetchone()[0] == 0:
        print(s0, st); break
PY
)
  if [ "$KIND" = p2 ]; then AD="P2 net $A_NET (sha256 $(sha256sum $A_NET | cut -c1-16)) + p2_search.py $ARGS"
  else AD="legacy: HONEST=1 HONEST_CPP=1 HONEST_K=64 MACRO_POLICY=$A_POL $A_ENV"; fi
  { echo "WEEKLY CHECK $D (P2 era; pre-registered $(date '+%F %T %Z'), before any run)"
    echo "seeds: seed_i = $S0 + i*$ST, i=0..999 (checked unused: results.db and all nets/p2 per-seed files; all < 2e9)"
    echo "A (last confirmed, MAINLINE_CONFIRMED.env): $AD"
    echo "B (next stack): P2 net $B_NET (= $C, latest p1d checkpoint at registration; sha256 $(sha256sum $B_NET | cut -c1-16)) + p2_search.py $ARGS"
    echo "test: exact two-sided McNemar on these 1000 seeds only. B >= A in wins -> B becomes the confirmed mainline; B < A -> A stays."; } > $P
fi
S0=$(sed -n 2p $P | sed -E 's/.*= ([0-9]+) \+.*/\1/'); ST=$(sed -n 2p $P | sed -E 's/.*i\*([0-9]+),.*/\1/')
B_NET=$(sed -n 4p $P | sed -E 's/.*P2 net ([^ ]+) .*/\1/')
./p1d_pause.sh
if [ "$KIND" = p2 ]; then
  nice -n 5 .venv_train/bin/python p2_search.py $A_NET $S0 1000 $ST $ARGS --out sim_logs/weekly/W${T}_A.jsonl >> sim_logs/weekly/W${T}.log 2>&1
  A_SRC=sim_logs/weekly/W${T}_A.jsonl
else
  SEED0=$S0 SEEDSTEP=$ST PAR=14 ./run_honest.sh weekly${T}_A 1000 7200 "HONEST=1 HONEST_CPP=1 HONEST_K=64 MACRO_POLICY=$A_POL $A_ENV TRACE=1" "weekly check $D: A last confirmed"
  python3 ledger.py ingest > /dev/null; A_SRC=sim_logs/honest/weekly${T}_A
fi
nice -n 5 .venv_train/bin/python p2_search.py $B_NET $S0 1000 $ST $ARGS --out sim_logs/weekly/W${T}_B.jsonl >> sim_logs/weekly/W${T}.log 2>&1
python3 p2_compare.py $A_SRC sim_logs/weekly/W${T}_B.jsonl 1000 | tee sim_logs/weekly/RESULT_$D.txt
rc=${PIPESTATUS[0]}
./p1d_resume.sh
exit $rc
