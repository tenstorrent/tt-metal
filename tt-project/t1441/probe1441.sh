#!/bin/bash
# probe1441.sh: task #1441's hand-off probe for the control2 job (chain c2). Read-only. Exit 0 once the job's rows
# are measured (post.c2.done) or its driver ended without them; exit 1 while the job waits or runs. The not-yet line
# is the same on every call: the job id and the broker's state are in c2.state and c2.log beside this file.
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/t1441
x=$(awk '$2=="job"{id=$3} END{print id}' "$T/c2.state" 2>/dev/null)
if test -e $T/post.c2.done; then echo "t1441 control2 rows are measured: job ${x:-none} (owl scene, text matched and as written)"; exit 0; fi
RUN=tt-project/state/runs/5220
if test -e $RUN/go1441.rc; then echo "t1441 chain c2 ended without rows (rc $(cat $RUN/go1441.rc)): job ${x:-none}"; exit 0; fi
echo "t1441 waiting on the blx04 broker: the control2 job of chain c2 (owl scene, text matched and as written) has not ended"; exit 1
