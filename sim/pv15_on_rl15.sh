#!/bin/bash
# PV15 re-check on top of round 15 (coordinator 2026-12-03): only if PV15's eval500 (stacked mainline, rl11) is >= 237 AND
# round 15 was adopted. Paired holdout-150: rl15 + PV15 vs rl15 + PV10. Stack POTION_VALUE=15 (unconfirmed) only if not worse.
cd "$HOME/sts"
W=$(python3 -c "import sqlite3;r=sqlite3.connect('sim_logs/results.db').execute(\"select count(*),sum(win) from seeds where run='eval500_g99_pv15'\").fetchone();print(r[1] if r[0]==500 else -1)")
grep -q "^adopted" sim_logs/ADOPT_rl15.txt 2>/dev/null && [ "$W" -ge 237 ] || { echo "skip: PV15 eval500=$W or round 15 not adopted" | tee sim_logs/PV15_on_rl15.txt; exit 0; }
P1=nets/exi1/rollout.npz; X="MACRO_MAPFEAT=1 HONEST_ROOT_NET=$P1 HONEST_ROOT_C=5 HONEST_ROLLOUT_NET=$P1 HONEST_GAMMA_BOSS=0.99"
POL=nets/rl15/pol_gate.npz ARM=holdout_rl15_pv10 EXTRA_ENV="$X POTION_VALUE=10" ./holdout_pol.sh
POL=nets/rl15/pol_gate.npz ARM=holdout_rl15_pv15 EXTRA_ENV="$X POTION_VALUE=15" ./holdout_pol.sh
python3 ledger.py ingest > /dev/null
python3 ledger.py compare holdout_rl15_pv10 holdout_rl15_pv15 | sed -n 3,6p | tee sim_logs/PV15_on_rl15.txt
R=$(python3 -c "
import sqlite3;c=sqlite3.connect('sim_logs/results.db')
a=dict(c.execute(\"select seed,win from seeds where run='holdout_rl15_pv10'\").fetchall());b=dict(c.execute(\"select seed,win from seeds where run='holdout_rl15_pv15'\").fetchall())
s=[k for k in a if k in b];print(sum(a[k] for k in s),sum(b[k] for k in s))")
set -- $R
if [ "$2" -ge "$1" ]; then
  cp MAINLINE.env MAINLINE.env.pre_pv15
  sed -i 's/POTION_VALUE=10/POTION_VALUE=15/; 1s|^|# + POTION_VALUE=15 (UNCONFIRMED; pv15_on_rl15.sh: holdout rl15+PV15 '"$2"' vs rl15+PV10 '"$1"')\n|' MAINLINE.env
  cp MAINLINE.env /mnt/c/Code/AscensionAI/sim/
  printf '\n**%s, POTION_VALUE=15 on top of round 15** (cheap): screen 81 vs 74; eval500 %s vs 237; holdout rl15+PV15 %s vs rl15+PV10 %s. Adopted, unconfirmed.\n' "$(date +%F)" "$W" "$2" "$1" >> /mnt/c/Code/AscensionAI/docs/experiments/ADOPTION_RULE.md
  echo "stacked PV15" | tee -a sim_logs/PV15_on_rl15.txt
else
  echo "PV15 worse on top of round 15: not stacked" | tee -a sim_logs/PV15_on_rl15.txt
fi
