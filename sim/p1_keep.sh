#!/bin/bash
# Keep a numbered copy of OUT/ppo.pt every 100 iterations (ppo.pt itself is overwritten every 10).
cd "$HOME/sts"; OUT=${OUT:-nets/p1d}
while [ ! -f $OUT/STOP ]; do
  it=$(.venv_train/bin/python -c "import torch;print(torch.load('$OUT/ppo.pt',map_location='cpu')['it'])" 2>/dev/null)
  [ -n "$it" ] && [ ! -f $OUT/ckpt_it$((it/100*100)).pt ] && cp $OUT/ppo.pt $OUT/ckpt_it$((it/100*100)).pt
  sleep 600
done
