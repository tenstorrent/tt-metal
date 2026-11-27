#!/bin/bash
# t789: fetch run B (10 s rows) from exabox and write its rows. CPU and ssh (through submit.sh) only.
cd /home/smarton/fasth3/tt-metal || exit 1
D=/home/smarton/fasth3/data/t789; run=t789-b243-1127T112515
tt-project/exabox/submit.sh fetch $run > $D/fetch-b243.log 2>&1 < /dev/null || { echo "fetch failed: $(tail -1 $D/fetch-b243.log)"; exit 1; }
python_env/bin/python tt-project/t789/rows789.py /home/smarton/fasth3/data/exabox/$run/out/*/results.jsonl > $D/rows-b243.txt 2>&1 || { echo "rows failed"; exit 1; }
echo "rows: $D/rows-b243.txt ($(grep -c '^-- f' $D/rows-b243.txt) cells)"
