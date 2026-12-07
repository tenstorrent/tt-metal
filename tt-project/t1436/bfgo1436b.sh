#!/bin/bash
# Task 1436, on a Beanfield box: start the render driver unless one runs (bfgo1436.sh restarts a running driver and would
# leave its render running beside the new one). Safe to run twice. usage: bfgo1436b.sh [r2v]
B=/home/smarton/fasth3-ref1436
d=$(cat $B/job/driver.pid 2> /dev/null)
if [ -n "$d" ] && grep -qa bf1436 /proc/$d/cmdline 2> /dev/null; then echo "$(hostname -s) $(date -u +%FT%TZ) a driver runs already (pid $d): left as it is"; exit 0; fi
RESTART=1 SMOKE=0 exec bash $B/code/bfstart1436.sh "$@"
