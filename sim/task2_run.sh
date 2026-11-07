#!/bin/bash
cd /home/USER/sts_gym_spike || exit 1
source .venv/bin/activate
python test_combat_features.py || exit 1
