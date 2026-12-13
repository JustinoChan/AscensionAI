#!/bin/bash
# After arm B of the pre-registered P2 confirm test (sim_logs/PREREG_p2_confirm.txt) has all 1000 seeds: compute the
# verdict exactly as registered, adopt P2 iff B wins > A wins and p < 0.05, log it in ADOPTION_RULE.md, push.
cd "$HOME/sts"; R=/mnt/c/Code/AscensionAI
while [ "$(wc -l < nets/p2/p2conf_B.jsonl 2>/dev/null || echo 0)" -lt 1000 ]; do sleep 120; done
O=sim_logs/P2_CONFIRM_RESULT.txt
python3 p2_compare.py sim_logs/honest/p2conf_A nets/p2/p2conf_B.jsonl 1000 > $O || { echo "INCOMPLETE" >> $O; exit 1; }
read WA WB P N <<< $(grep VERDICT_STATS $O | sed -E 's/.*wa=([0-9]+) wb=([0-9]+) p=([0-9.e+-]+) n=([0-9]+)/\1 \2 \3 \4/')
PASS=$(python3 -c "print(int($WB > $WA and $P < 0.05))")
NET=nets/p2/eval500_net_ckpt_it3300.pt; ARGS="--K 8 --M 4 --pv 10 --c 5 --G 32"
if [ "$PASS" = 1 ]; then
  echo "VERDICT: PASS (B $WB vs A $WA of $N, p=$P) -> P2 adopted as the confirmed mainline" >> $O
  cp MAINLINE.env MAINLINE.env.pre_p2; cp MAINLINE_CONFIRMED.env MAINLINE_CONFIRMED.env.pre_p2
  { echo "# P2 adopted $(date +%F): single P1 net + honest K=8/M=4 search (pre-registered 1000 fresh seeds: $WB vs $WA, p=$P; sim_logs/P2_CONFIRM_RESULT.txt)."
    echo "# MAINLINE_KIND=p2 runs p2_search.py with MAINLINE_P2_NET / MAINLINE_P2_ARGS. MAINLINE_POLICY / MAINLINE_ENV below are the previous"
    echo "# (legacy CPU pipeline) mainline, kept for scripts that still source them (deck RL, gates)."
    echo "MAINLINE_KIND=p2"; echo "MAINLINE_P2_NET=$NET"; echo "MAINLINE_P2_ARGS=\"$ARGS\""; cat MAINLINE_CONFIRMED.env.pre_p2; } > MAINLINE_P2.env
  cp MAINLINE_P2.env MAINLINE_CONFIRMED.env.new && mv MAINLINE_CONFIRMED.env.new MAINLINE_CONFIRMED.env
  cp MAINLINE_P2.env MAINLINE.env.new && mv MAINLINE.env.new MAINLINE.env
  ST="**adopted, confirmed** (MAINLINE_KIND=p2)"
else
  echo "VERDICT: FAIL (B $WB vs A $WA of $N, p=$P) -> not adopted; mainline unchanged" >> $O
  ST="**not adopted**"
fi
python3 - "$WA" "$WB" "$P" "$ST" <<'PY'
import sys
wa, wb, p, st = sys.argv[1:]
f = "/mnt/c/Code/AscensionAI/docs/experiments/ADOPTION_RULE.md"; s = open(f).read()
s += ("\n**2026-12-13, P2 pre-registered confirm test** (expensive change; `sim/PREREG_p2_confirm.txt`). 1000 fresh seeds "
      "(70003 + i·1000099), paired:\n"
      "- A, the confirmed mainline (rl15 + honest K=64 + boss γ0.99 + PV10 + exi1): **%s/1000 (%.1f%%)**.\n"
      "- B, P2: one P1 entity-transformer net (p1d iteration 3300, frozen) for every decision + honest K=8/M=4 search with "
      "net play-outs, potions priced at 10: **%s/1000 (%.1f%%)**.\n"
      "- Exact McNemar **p=%s**. Status: %s.\n"
      "- Note: the laptop restarted mid-test; A resumed its missing seeds and B re-ran from seed 0 (see the PREREG resume note).\n"
      % (wa, int(wa) / 10, wb, int(wb) / 10, p, st))
open(f, "w").write(s)
PY
cp $O sim_logs/PREREG_p2_confirm.txt MAINLINE.env MAINLINE_CONFIRMED.env p2_compare.py p2_after_B.sh p1d_pause.sh p1d_resume.sh weekly_check_p2.sh weekly_trigger.sh $R/sim/ 2>/dev/null
[ -f MAINLINE_P2.env ] && cp MAINLINE_P2.env $R/sim/
MSG="P2 pre-registered confirm test: B $WB vs A $WA of 1000 fresh seeds, p=$P (auto-generated)" ./push_results.sh >> nets/p2/p2conf_B.log 2>&1
