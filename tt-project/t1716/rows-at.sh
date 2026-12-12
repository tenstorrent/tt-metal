#!/bin/bash
# Writes the raw device rows file at the given epoch (the 16:30 PST line of the rows file), and once more when the chain ends.
set -u
D=/home/smarton/fasth3/data/t1716; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
AT=${1:?epoch}
n=$((AT - $(date +%s))); [ $n -gt 0 ] && sleep $n
$PY $D/rows1716.py
i=0
while [ ! -e $D/f201/CHAIN-END ] && [ $i -lt 360 ]; do sleep 60; i=$((i + 1)); done
$PY $D/rows1716.py
