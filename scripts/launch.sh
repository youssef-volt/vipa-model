#!/usr/bin/env bash
# Launch the round-two chain detached from the notebook cell.
#   bash scripts/launch.sh [preset] [total_tokens]
# It waits for the corpus build to finish, then trains, tunes and samples,
# writing everything to /content/run.log.
set -e
cd /content/vipa-model
PRESET="${1:-large}"
TOKENS="${2:-400000000}"
setsid bash -c "while [ ! -f data/prepared/train.bin ]; do sleep 30; done; \
python scripts/round2_run.py train --preset $PRESET --total-tokens $TOKENS && \
python scripts/round2_run.py sft --preset $PRESET && \
python scripts/round2_run.py samples" < /dev/null > /content/run.log 2>&1 &
sleep 2
echo "launched: preset=$PRESET tokens=$TOKENS log=/content/run.log"
