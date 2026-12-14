#!/bin/bash
# Task 1879's retry_when (read-only): exit 0 once the scoring chain has ended, or once arm A first + last's pairs
# (lists nvsched-af and nvsched-tf) are scored and their rows are not yet sent to ltx-rt-mac (no sent.af); 1 while not.
D=/home/smarton/fasth3/data/t1879
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7418/chain1879.rc
if [ -e "$D/done.nvsched-af" ] && [ -e "$D/done.nvsched-tf" ] && [ ! -e "$D/sent.af" ]; then
  echo "task 1879: arm A first + last's pairs are scored, their rows are to send"; exit 0
fi
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check "$RC"
