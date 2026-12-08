#!/bin/bash
# wait1486.sh: model-free, read-only wake check of task 1486, run every few minutes by the harness from the
# project root. Exit 0 with `chain 1486: <the DONE line>` once chain1486.sh has written its DONE file
# (done | failed <cell> rc N | stopped | timeout); else the one fixed line below and exit 1.
# It opens no connection (no ssh) and writes nothing.
F=/home/smarton/fasth3/data/t1486/chain/DONE
if [ -e "$F" ]; then
  echo "chain 1486: $(head -n 1 "$F" | cut -c1-200)"
  exit 0
fi
echo "chain 1486: not done yet"
exit 1
