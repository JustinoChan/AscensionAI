#!/bin/bash
# Pause p1d self-play (it resumes from nets/p1d/ppo.pt); the watcher and keeper exit on their next wake-up.
cd "$HOME/sts"; touch nets/p1d/STOP; P=$(pgrep -f "p1_ppo.py nets/p1d"); [ -n "$P" ] && kill $P; sleep 60
