#!/usr/bin/env bash
# Clone (or update) the repo in a Colab runtime, install, and run a stage.
#   bash bootstrap.sh probe
#   bash bootstrap.sh all --preset large --total-tokens 1200000000
set -e
cd /content
if [ ! -d vipa-model/.git ]; then
  git clone -q https://github.com/youssef-volt/vipa-model.git vipa-model
fi
cd vipa-model
git pull -q --ff-only || true
pip install -q -r requirements.txt
exec python scripts/round2_run.py "$@"
