#!/bin/bash
# finish1745.sh: task 1745's last mechanical step, after chain1745 has ended and lineE1745.json is written:
# the final table, the state line, and the sub-section put into the as-served table file. No device, CPU only, seconds.
set -eu
R=/home/smarton/fasth3/tt-metal; M=/home/smarton/fasth3/data/console-lines/measures
PY="$R/python_env/bin/python -I"
grep -q CHAIN-END $R/tt-project/state/runs/6850/chain1745.log || { echo "chain1745 has not ended"; exit 1; }
test -f $R/tt-project/t1745/lineE1745.json || { echo "lineE1745.json is not written"; exit 1; }
cd $R
$PY tt-project/t1745/table1745.py $M/table1745.md $M/table1745.json | tail -16 | cut -c1-200
$PY tt-project/t1745/eq1745.py tt-project/t1745/eq1745.json tt-project/t1745/eq1745.md | tail -3 | cut -c1-200
$PY tt-project/t1745/state1745.py $M/table1745.json > $M/state1745.txt
$PY tt-project/t1745/flash1745.py | cut -c1-300
{ cat tt-project/t1745/eq1745.block.md
  printf '\n#### Three Flash rows against Console (messages 5176 and 5177; the arms of task #1736)\n\n'
  cat tt-project/t1745/flash1745.block.md tt-project/t1745/flashnotes1745.md
  printf '%s\n' '- **The two stock first+last figures (source: task 1736, `/home/smarton/fasth3/data/flash-sol/post/LINE-seconds.md`, word for word).**'
  awk '/^## The line/{f=1;next} /^## /{f=0} f' /home/smarton/fasth3/data/flash-sol/post/LINE-seconds.md | sed '/^$/d'
  cat tt-project/t1745/xcheck1745.md 2>/dev/null
} > $M/blocks1745.md
$PY tt-project/t1745/section1745.py /home/smarton/fasth3/private/best-timings/TABLE.md $M/table1745.md $M/table1745.json \
  $M/console-records.json tt-project/t1745/under1745.md $M/state1745.txt $M/blocks1745.md
cut -c1-900 $M/state1745.txt
