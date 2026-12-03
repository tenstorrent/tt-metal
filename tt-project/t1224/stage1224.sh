#!/bin/bash
# stage1224.sh: task 1224's CPU stage runs, one after another (fasth3-cpu: one process, 4 threads, cores 16-23).
set -u
R=/home/smarton/fasth3/tt-metal/tt-project
O=/home/smarton/fasth3/data/t1224/stage1224
cd /tmp
for part in lx still; do
  "$R/harness/bin/fasth3-cpu" /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B "$R/t1224/stage1224.py" "$part" "$O" || exit 1
done
