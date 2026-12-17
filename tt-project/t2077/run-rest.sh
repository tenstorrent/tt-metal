#!/bin/bash
# usage: run-rest.sh  (all clips: loud, dnsmos, nisqa already done for calibration rows are skipped; then spk, then sync; one process at a time)
cd /tmp; T=/home/smarton/fasth3/tt-metal/tt-project/t2077
bash $T/run-measures.sh $T/inventory.tsv
V=/home/smarton/fasth3/data/t2077/venv/bin/python; O=/home/smarton/fasth3/private/t2077-sound-scores; export OMP_NUM_THREADS=8
for m in spk sync; do
  echo "== $m $(date +%T)"; taskset -c 16-31,48-63 nice -n 19 $V -I $T/score2077.py $m $T/inventory.tsv $O/rows-$m.jsonl 2>&1 | grep -v Warning | cut -c1-240
done; echo "== finished all $(date +%T)"
