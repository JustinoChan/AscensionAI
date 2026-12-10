#!/bin/bash
# Every 90 min: greedy eval of the latest P1 checkpoint on the 500 p1-dev seeds (2100000017 + i*4339), no search.
cd "$HOME/sts"; OUT=${OUT:-nets/p1a}
while [ ! -f $OUT/STOP ]; do
  if [ -f $OUT/ppo.pt ]; then
    cp $OUT/ppo.pt /tmp/p1_eval_ckpt.pt
    it=$(.venv_train/bin/python -c "import torch;print(torch.load('/tmp/p1_eval_ckpt.pt',map_location='cpu')['it'])" 2>/dev/null)
    r=$(nice -n 5 .venv_train/bin/python p1_eval.py /tmp/p1_eval_ckpt.pt 2100000017 500 4339 2>/dev/null | tail -1)
    echo "{\"it\": $it, \"time\": \"$(date -Is)\", \"eval\": $r}" >> $OUT/evals.jsonl
  fi
  sleep 5400
done
