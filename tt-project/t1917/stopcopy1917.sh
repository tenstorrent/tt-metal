#!/bin/bash
# task 1917: end one of my own cpu1917.sh runs at its next saved block (it leaves with code 75 and keeps block-ckpt.pt).
# stopcopy1917.sh <alias> <T of the run> <rc file of its remote detach>
set -u
H=${1:?alias}; T=${2:?T}; RC=${3:?rc file}
ssh -o BatchMode=yes -o ConnectTimeout=15 "$H" "touch $T/stop; n=0; while [ ! -e $RC ] && [ \$n -lt 240 ]; do sleep 10; n=\$((n+1)); done
  if [ -e $RC ]; then echo \"left with code \$(cat $RC) at \$(TZ=America/Los_Angeles date '+%H:%M:%S PST')\"; rm -f $T/stop; else echo 'still there after 40 min'; exit 3; fi
  ls -l --time-style=+%H:%M:%SZ $T/*/block-ckpt.pt 2>/dev/null; tail -n 2 $T/*/run.log | cut -c1-200"
