#!/bin/bash
cd /home/USER/sts_gym_spike || exit 1
source .venv/bin/activate
python test_np_parity.py
