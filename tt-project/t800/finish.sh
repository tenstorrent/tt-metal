#!/bin/bash
# after probe.sh passes: fetch both runs, print the rows reconciled and the lines that show cache reuse
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/t800; D=/home/smarton/fasth3/data/exabox
for r in t800-batch-1127T112650 $(grep -v '^FAILED' $T/run2.run 2>/dev/null); do
  tt-project/exabox/submit.sh fetch $r 2>&1 | tail -2
  echo "== $r: $(tr '\n' ' ' < $D/$r/run.rc 2>/dev/null)"
  python3 $T/reconcile.py $D/$r/batch-rows.jsonl; md5sum $D/$r/mp4/*.mp4 2>/dev/null
  grep -hE 'fh-batch (plan|model load|cold generation)|kernels: cache|kernel cache|H3_BATCH_EXIT|HIT|took the build|no build job|now runs the build|device step rc' $D/$r/*.log $D/$r/*.out 2>/dev/null | cut -c1-240 | tail -40
done
grep -nE '240600|t800-share' tt-project/exabox/JOBS.md | cut -c1-200
