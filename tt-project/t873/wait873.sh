#!/bin/bash
# retry_when of t873 (read-only): 0 once the exabox profile run ended, 1 while it has not (or the connection is down).
# The blx04 A/B (job 897) is in and judged (NOTES.md, result 1).
R=/home/smarton/fasth3/tt-metal; RUN=t873-swap-1128T002217
timeout 50 $R/tt-project/exabox/submit.sh status $RUN > /dev/null 2>&1; ex=$?
[ $ex != 0 ] || { echo "exabox run $RUN ended"; exit 0; }
echo "waiting on exabox job 242186 on bh-glx-120-a06u08, run $RUN (status rc $ex)"; exit 1
