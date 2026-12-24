#!/usr/bin/env bash
# Leave exactly one waiter for the corpus, then let it launch the chain.
pkill -f 'while \[ ! -f data/prepared/train.bin' || true
sleep 1
cd /content/vipa-model
setsid bash -c 'while [ ! -f data/prepared/train.bin ]; do sleep 30; done; python scripts/round2_run.py train --preset large --total-tokens 400000000 && python scripts/round2_run.py sft --preset large && python scripts/round2_run.py samples' < /dev/null > /content/run.log 2>&1 &
sleep 2
echo waiters=$(pgrep -fc 'while \[ ! -f') prep=$(pgrep -fc 'round2_run.py prep')
