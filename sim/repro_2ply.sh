#!/bin/bash
# Sanity check: re-run 42 of job 126's Act 2 boss starts (seeds 999997013+20000+w*31+i*434, w<14, i<3) with job 136's
# harness (PRIOR_MCTS + PRIOR_MCTS_BASEG) and compare the 2-ply+gamma ("twog") outcome per seed with job 126's record.
cd "$HOME/sts"
MAIN="MACRO_MAPFEAT=1 MACRO_POLICY=nets/rl11/pol_gate.npz POTION_VALUE=10"; OUT=sim_logs/repro_2ply
for w in $(seq 0 13); do
  env $MAIN PRIOR_NET=nets/exi1/rollout.npz PRIOR_MCTS=nets/val1/value.npz PRIOR_MCTS_BASEG=1 PRIOR_MCTS_SIMS=400 GATE_ACT=2 GATE_SEEDSTEP=434 \
    nice -n 5 .venv/bin/python boss_prior_gate.py $((999997013 + 20000 + w*31)) 3 $OUT >> $OUT.log 2>/dev/null &
done; wait
python3 - <<'PY' | tee sim_logs/REPRO_2ply.txt
import json, glob, os
same = diff = 0; rows = []
for f in glob.glob("sim_logs/repro_2ply/seed_*.json"):
    r = json.load(open(f)); o = "sim_logs/boss_2ply_a2/" + os.path.basename(f)
    if "twog" not in r or not os.path.exists(o):
        continue
    q = json.load(open(o))
    if "twog" not in q:
        continue
    a, b = (r["twog"]["won"], r["twog"]["hp_end"], r["twog"]["steps"]), (q["twog"]["won"], q["twog"]["hp_end"], q["twog"]["steps"])
    same += a == b; diff += a != b; rows.append((r["seed"], b, a))
print("twog identical (won, hp_end, steps) on %d of %d seeds" % (same, same + diff))
print("job126 twog wins %d, rerun twog wins %d, rerun base(1-ply+g) wins %d" % (
    sum(b[0] for _, b, a in rows), sum(a[0] for _, b, a in rows),
    sum(json.load(open("sim_logs/repro_2ply/seed_%d.json" % s))["base"]["won"] for s, _, _ in rows)))
for s, b, a in rows[:8]:
    print(s, "job126", b, "rerun", a)
PY
