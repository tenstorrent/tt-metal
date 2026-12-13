#!/bin/bash
# commit1764.sh <rc file of the device chain>: waits for the chain to end, then commits its log and send logs with tp-commit,
# so the tracked chain.log is not left modified in the project root between two runs of the task.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
RC=$1; C=tt-project/t1764/chain
for i in $(seq 1 400); do [ -s "$RC" ] && break; sleep 15; done  # up to 100 min
tt-project/harness/bin/tp-commit "tt-project: t1764 chain log and send logs (chain rc $(cat "$RC" 2> /dev/null))" $C/chain.log $(ls $C/ab2-* 2> /dev/null)
