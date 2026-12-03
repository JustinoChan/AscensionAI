#!/bin/bash
# Stacking rule (ADOPTION_RULE.md) for round 15, a cheap change (deck policy, no extra compute): adopt into MAINLINE.env
# (unconfirmed) iff on the same 1000 seeds (eval500 + eval500b) round 15 wins >= the stacked mainline (rl11 + gamma 0.99).
cd "$HOME/sts"
R=$(python3 - <<'PY'
import sqlite3
c = sqlite3.connect("sim_logs/results.db")
d = lambda r: dict(c.execute("select seed, win from seeds where run=?", (r,)).fetchall())
a = b = n = 0
for p in ("eval500_", "eval500b_"):
    A, B = d(p + "rl11_g99"), d(p + "rl15_main")
    for s in A:
        if s in B: n += 1; a += A[s]; b += B[s]
print(n, a, b)
PY
)
set -- $R; N=$1; A=$2; B=$3
echo "round 15 vs stacked mainline on $N paired seeds: $B vs $A" | tee sim_logs/ADOPT_rl15.txt
[ "$N" = 1000 ] && [ "$B" -ge "$A" ] || { echo "not adopted" | tee -a sim_logs/ADOPT_rl15.txt; exit 0; }
cp MAINLINE.env MAINLINE.env.pre_rl15
python3 - <<'PY'
s = open("MAINLINE.env").read()
s = s.replace("MAINLINE_POLICY=nets/rl11/pol_gate.npz", "MAINLINE_POLICY=nets/rl15/pol_gate.npz")
s = s.replace("MAINLINE_EVAL500=eval500_rl11_g99", "MAINLINE_EVAL500=eval500_rl15_main").replace("MAINLINE_EVAL500B=eval500b_rl11_g99", "MAINLINE_EVAL500B=eval500b_rl15_main")
s = "# 2026-12 stacking rule: + round 15 deck policy (UNCONFIRMED; adopt_rl15.sh, sim_logs/ADOPT_rl15.txt)\n" + s
open("MAINLINE.env.new", "w").write(s)
PY
mv MAINLINE.env.new MAINLINE.env; cp MAINLINE.env /mnt/c/Code/AscensionAI/sim/
printf '\n**%s, round 15 deck policy** (cheap): eval500 257 vs 237; eval500 + eval500b %s vs %s on the same 1000 seeds. Adopted, unconfirmed.\n' "$(date +%F)" "$B" "$A" >> /mnt/c/Code/AscensionAI/docs/experiments/ADOPTION_RULE.md
echo "adopted (unconfirmed)" | tee -a sim_logs/ADOPT_rl15.txt
