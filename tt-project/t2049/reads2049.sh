#!/bin/bash
# The reads after the pair job, in the pass line's order: background (bar 2), picture rows (bars 1, 4, 7 and the
# first pass, with the difference sheet), the judge's lines, then the voice rows (bars 5, 6). One line per part.
cd /home/smarton/fasth3/tt-metal || exit 2
R=/home/smarton/fasth3/data/t2049/read; mkdir -p $R
bash tt-project/t2049/after2049.sh bg
bash tt-project/t2049/after2049.sh pic
python3 tt-project/t2049/judge2049.py $R/rows-small1.jsonl > $R/judge.txt 2>&1; echo "reads2049 judge rc=$? lines=$(wc -l < $R/judge.txt)"
grep -a "^BAR" $R/judge.txt
bash tt-project/t2049/after2049.sh voice
echo "reads2049 done"
