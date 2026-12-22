#!/bin/bash
# Apply the weekly-check rule (ADOPTION_RULE.md; sim_logs/PREREG_weekly_<D>.txt) once RESULT_<D>.txt exists:
# B >= A in wins -> B (its frozen net + the same search args) becomes the confirmed mainline; else A stays. Logs and pushes.
cd "$HOME/sts"; D=$1; R=sim_logs/weekly/RESULT_$D.txt; P=sim_logs/PREREG_weekly_$D.txt
while [ ! -f $R ] || ! grep -q VERDICT_STATS $R; do sleep 120; done
read WA WB PV N <<< $(grep VERDICT_STATS $R | sed -E 's/.*wa=([0-9]+) wb=([0-9]+) p=([0-9.e+-]+) n=([0-9]+)/\1 \2 \3 \4/')
B_NET=$(sed -n 4p $P | sed -E 's/.*P2 net ([^ ]+) .*/\1/'); A_NET=$(sed -n 3p $P | sed -E 's/.*P2 net ([^ ]+) .*/\1/'); ARGS=$(bash -c 'source MAINLINE_CONFIRMED.env; echo $MAINLINE_P2_ARGS')
if [ "$N" -ge 1000 ] && [ "$WB" -ge "$WA" ]; then
  cp MAINLINE_CONFIRMED.env MAINLINE_CONFIRMED.pre_weekly_$D.env; cp MAINLINE.env MAINLINE.pre_weekly_$D.env
  python3 - "$B_NET" "$D" "$WB" "$WA" "$PV" <<'PY'
import sys, re
net, d, wb, wa, p = sys.argv[1:]
s = open("MAINLINE_CONFIRMED.env").read()
s = re.sub(r"^MAINLINE_P2_NET=.*$", "MAINLINE_P2_NET=" + net, s, flags=re.M)
s = "# CONFIRMED %s weekly check: next stack (%s) %s vs %s of 1000 fresh pre-registered seeds, p=%s.\n" % (d, net, wb, wa, p) + s
open("MAINLINE_P2.env.new", "w").write(s)
PY
  cp MAINLINE_P2.env.new MAINLINE_CONFIRMED.env.new && mv MAINLINE_CONFIRMED.env.new MAINLINE_CONFIRMED.env
  cp MAINLINE_P2.env.new MAINLINE.env.new && mv MAINLINE.env.new MAINLINE.env; mv MAINLINE_P2.env.new MAINLINE_P2.env
  ST="B >= A: **confirmed**; MAINLINE_P2_NET = $B_NET"
else
  ST="B < A: A stays confirmed (no change)"
fi
echo "DECISION: $ST" >> $R
printf '\n**Weekly check, %s** (P2 era; pre-registered: `sim_logs/PREREG_weekly_%s.txt`). 1000 fresh seeds, paired, both arms honest K=8/M=4 search:\n- A, last confirmed (%s): **%s/1000**.\n- B, next stack (%s): **%s/1000**.\n- Exact McNemar p=%s. %s.\n' "$D" "$D" "$A_NET" "$WA" "$B_NET" "$WB" "$PV" "$ST" >> /mnt/c/Code/AscensionAI/docs/experiments/ADOPTION_RULE.md
cp $R $P MAINLINE.env MAINLINE_CONFIRMED.env MAINLINE_P2.env weekly_adopt_p2.sh p1_chain.sh /mnt/c/Code/AscensionAI/sim/
MSG="Weekly check $D: B $WB vs A $WA of 1000, p=$PV (auto-generated)" ./push_results.sh >> sim_logs/weekly/W$(echo $D | tr -d -).log 2>&1
