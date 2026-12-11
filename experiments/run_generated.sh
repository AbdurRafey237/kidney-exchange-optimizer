#!/usr/bin/env bash
# Runs experiments E2-E10 sequentially (E1 is experiments/e1_scaling.py).
set -e
cd "$(dirname "$0")/.."
S=${SEEDS:-20}
python3 experiments/e_generated.py validate --seeds 30
python3 experiments/e_generated.py population --seeds $S
python3 experiments/e_generated.py cap --seeds $S
python3 experiments/e_generated.py fairness --seeds $S
python3 experiments/e_generated.py failure --seeds $S
python3 experiments/e_generated.py dynamic --seeds $S
python3 experiments/e_generated.py picef --seeds 5
python3 experiments/e_generated.py cfdirect
