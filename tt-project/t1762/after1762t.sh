#!/bin/bash
# after1762t.sh RC_FILE: waits for the dense-tail chain's rc file (at most 100 min), then, if the chain fetched its
# clips (rc 0), runs the read (post1762t.sh through fasth3-cpu) and writes the rows (rows1762t.py) to
# /home/smarton/fasth3/private/flash-still/rows/dt/rows.txt. No device, no box. Last line: AFTER1762T DONE rc=<chain rc>.
R=/home/smarton/fasth3/tt-metal; RC=$1; W=/home/smarton/fasth3/private/flash-still/rows/dt
cd $R || exit 3
t0=$(date +%s)
while [ ! -s "$RC" ]; do
  [ $(( $(date +%s) - t0 )) -gt 6000 ] && { echo "AFTER1762T DONE rc=timeout"; exit 1; }
  sleep 20
done
c=$(tr -dc '0-9' < "$RC" | cut -c1-3)
echo "chain rc $c at $(date -u +%H:%M:%S) UTC"
if [ "$c" != 0 ]; then echo "AFTER1762T DONE rc=$c"; exit 0; fi
tt-project/harness/bin/fasth3-cpu bash tt-project/t1762/post1762t.sh; echo "post rc $?"
mkdir -p $W
python_env/bin/python -I tt-project/t1762/rows1762t.py > $W/rows.txt.tmp 2> $W/rows.err && mv $W/rows.txt.tmp $W/rows.txt
echo "rows rc $? lines $(wc -l < $W/rows.txt 2>/dev/null)"
echo "AFTER1762T DONE rc=0"
