#!/bin/bash
# usage: run-sync.sh  (SyncNet over inv-sync.tsv: 6 t2058 voice, 2 extra, 6 t2058 refpic, 43 calibration: momo, t2062 srv, hedgehog, mallow, coffee, then the 19 other clips of the human speaking scene: t2062 fast31a e41 e51, erosmax-fast momo, mystic momo; one process, 8 threads, nice 19; done labels are skipped)
cd /tmp; T=/home/smarton/fasth3/tt-metal/tt-project/t2077
V=/home/smarton/fasth3/data/t2077/venv/bin/python; O=/home/smarton/fasth3/private/t2077-sound-scores; export OMP_NUM_THREADS=8
echo "== sync $(date +%T)"
taskset -c 16-31,48-63 nice -n 19 $V -I $T/score2077.py sync $T/inv-sync.tsv $O/rows-sync.jsonl 2>&1 | grep -v Warning | cut -c1-240
echo "== finished all $(date +%T) rows $(wc -l < $O/rows-sync.jsonl)"
