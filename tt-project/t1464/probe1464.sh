#!/bin/bash
# probe1464.sh: the wait of task 1464 since run 5393 (model-free, read-only, a second or two).
# Passes once the detached scoring job score1464c of run 5393 (list-port-all.txt, Beanfield route) has ended,
# whatever its outcome; every other result is exit 1. It prints the same line each time.
# (Until 18:35 PST 12-07 it waited on the exabox drivers score1445c and score1464b; both were stopped then.)
T=/home/smarton/fasth3/tt-metal/tt-project
echo "task 1464 waits on the detached scoring job score1464c (tt-project/state/runs/5393/score1464c.rc)"
"$T/harness/bin/ttp" detach --check "$T/state/runs/5393/score1464c.rc" >/dev/null 2>&1
case $? in 0|4) exit 0 ;; *) exit 1 ;; esac
