#!/bin/bash
# probex1418.sh: task #1418's hand-off probe for the control job (chain x). Read-only. Exit 0 once the control job's
# rows are measured (post.x.done) or its driver ended without them; exit 1 while the job waits or runs. The not-yet
# line is the same on every call: the job id and the broker's state are in x.state and x.log beside this file.
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/t1418
RUN=tt-project/state/runs/5188
x=$(awk '$2=="job"{id=$3} END{print id}' "$T/x.state" 2>/dev/null)
if test -e $T/post.x.done; then echo "t1418 control rows are measured: job ${x:-none} (control scenes ex1 and ex6, arm S)"; exit 0; fi
if test -e $RUN/go1418x2.rc; then echo "t1418 chain x ended without rows (rc $(cat $RUN/go1418x2.rc)): job ${x:-none}"; exit 0; fi
echo "t1418 waiting on the blx04 broker: the control job of chain x (scenes ex1 and ex6, arm S) has not ended"; exit 1
