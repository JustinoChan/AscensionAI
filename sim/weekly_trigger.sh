#!/bin/bash
# Called by the watchdog every 15 min: on Mondays from 08:00 (first: 2026-12-07) queue the weekly check + a push, once.
cd "$HOME/sts"
D=$(date +%F); [ "$(date +%u)" = 1 ] && [ "$(date +%H)" -ge 8 ] && [[ "$D" > "2026-12-06" ]] || exit 0
M=sim_logs/weekly/QUEUED_$D; [ -f $M ] && exit 0
python3 jobq.py add "WEEKLY CHECK $D: stacked mainline vs last confirmed, 1000 fresh pre-registered seeds" -- "./weekly_check_p2.sh $D" > /dev/null
python3 jobq.py add "push results (weekly check $D)" -- "MSG=\"Weekly check $D (auto-generated)\" ./push_results.sh" > /dev/null
F=sim_logs/weekly/AFTER_$D.txt                     # optional follow-up jobs: lines "est_hours|name|command"
[ -f $F ] && while IFS='|' read -r EST NAME CMD; do
  [ -n "$CMD" ] && python3 jobq.py add "$NAME" -- "$CMD" > /dev/null &&     python3 jobq.py est $(python3 -c "import json;print(json.load(open('sim_logs/jobs/queue.json'))['jobs'][-1]['id'])") $EST > /dev/null
done < $F
touch $M; echo "[$(date '+%F %T')] weekly check $D queued" >> sim_logs/overnight/watchdog.log
