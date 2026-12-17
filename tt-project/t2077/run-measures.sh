#!/bin/bash
# usage: run-measures.sh INV.tsv  (loud, dnsmos, nisqa one after the other, one process at a time, rows appended to the task out folder)
V=/home/smarton/fasth3/data/t2077/venv/bin/python; S=/home/smarton/fasth3/tt-metal/tt-project/t2077/score2077.py
O=/home/smarton/fasth3/private/t2077-sound-scores; export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
for m in loud dnsmos nisqa; do
  echo "== $m $(date +%T)"; taskset -c 16-31,48-63 nice -n 19 $V -I $S $m "$1" $O/rows-$m.jsonl 2>&1 | grep -v Warning | cut -c1-240
done; echo "== finished $(date +%T)"
