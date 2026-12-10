#!/bin/bash
# task 1678: rebuild the reference's index files, then mark forward 1 done. Run on yyz2-c31u02 in the task folder.
cd /mnt/raid/smarton/fasth3-t1678 || exit 8
[ "$(hostname -s)" = bh-glx-803-c31u02 ] || exit 9
p=$(tr -dc 0-9 < job.pid); [ -n "$p" ] && [ -r /proc/$p/cmdline ] && { echo "job still alive: $p"; exit 7; }
for PY in lnk/venv/bin/python /mnt/raid/smarton/fasth3-t1659/cpubf16/venv/bin/python python3; do $PY -I -B -c "import numpy" 2> /dev/null && break; done
nice -n 19 $PY -I -B bin/fixidx1678.py ref || exit 6
date -u +%FT%TZ > ref/DONE && echo done > state
bash bin/statusref1678.sh
ls -la ref/idx-*; du -s --block-size=1G ref dev
ps -eo pid,ni,etimes,args --sort=-pcpu | grep -v "ps -eo" | head -5 | cut -c1-160
