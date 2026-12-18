#!/bin/bash
# commit only the model folder; retries once after pre-commit reformatting
cd /home/ttuser/bringup-gemma4-12b-p300/tt-metal
P=models/autoports/google_gemma_4_12b_it
for i in 1 2 3; do
  git add $P && git commit -q -m "$1" -- $P >/dev/null 2>&1 && break
  sleep 2
done
git log --oneline -1
