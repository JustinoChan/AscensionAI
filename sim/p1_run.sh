#!/bin/bash
# P1b self-play PPO run (from scratch unless INIT is set). Resumable and self-restarting: on a crash (e.g. WSL CUDA
# "device not ready") it resumes from OUT/ppo.pt after 30 s. Stop with: touch OUT/STOP
cd "$HOME/sts"
OUT=${OUT:-nets/p1a}; mkdir -p $OUT
export OMP_NUM_THREADS=2
while [ ! -f $OUT/STOP ]; do
  nice -n 5 .venv_train/bin/python p1_ppo.py $OUT --ne 512 --L 32 --mb 2048 --save_every 10 --restart_p ${RESTART_P:-0.25} ${EXTRA} ${INIT:+--init $INIT} >> $OUT/run.log 2>&1
  echo "$(date) exited $?" >> $OUT/restarts.log; sleep 30
done
