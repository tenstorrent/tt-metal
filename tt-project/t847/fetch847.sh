#!/bin/bash
# fetch847.sh: fetch task #847's two exabox runs once both have ended and write the stage-start reader's output
# beside its rows. Read-only on exabox; run from anywhere. A failed fetch is reported and left for a rerun.
cd /home/smarton/fasth3/tt-metal || exit 5
D=/home/smarton/fasth3/data/exabox; A=exa-start-t847-1127T175217
for run in exa-small-t847-1127T174951 $A; do
  timeout 280 tt-project/exabox/submit.sh fetch $run || echo "[fetch847] fetch of $run failed (rc $?)"
done
[ -s $D/$A/start/results.jsonl ] && python3 -I tt-project/t847/sum847a.py $D/$A/start/results.jsonl > $D/$A/sum847a.txt 2>&1
exit 0
