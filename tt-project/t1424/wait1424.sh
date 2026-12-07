#!/bin/bash
# t1424 wait: wait1424.sh   (read-only, run from /home/smarton/fasth3/tt-metal, under a minute)
# Passes when the R-dark chains (c1424RO, c1424R10) and the 11-15 chain (c1424T1115) all ended, or when the R-dark chains
# ended 45 minutes ago and the 11-15 chain still has not (its rows then follow in a later wake). Prints probe1424.sh's
# line: the broker read afresh, with the read time.
D=tt-project/t1424
out=$(bash $D/probe1424.sh c1424T1115 c1424RO c1424R10); rc=$?
[ $rc = 0 ] && { echo "$out"; exit 0; }
if [ -e $D/c1424RO.done ] && [ -e $D/c1424R10.done ]; then
  t=$(stat -c %Y $D/c1424RO.done $D/c1424R10.done | sort -n | tail -1)
  if [ $(($(date +%s) - t)) -ge 2700 ]; then
    echo "ended (the R-dark chains 45 min ago; the 11-15 chain has not): ${out#waiting: }"; exit 0
  fi
fi
echo "$out"; exit 1
