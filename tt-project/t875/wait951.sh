#!/bin/bash
# wait951.sh: task 951's retry_when. Exit 0 once the 5 first-3 VBench logs of eros243f4 have their `VB ` line, or
# both scoring jobs (score951ra/rb of run 3483) ended or are gone (final951.py then says what is missing); 1 while
# they score. Read-only.
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t875; RUN=$G/tt-project/state/runs/3483
n=$(grep -l '^VB ' $R/vb/eros243f4_f4_k3s23_s[0-4].log 2> /dev/null | wc -l)
echo "task 951 waits on the first-3 VBench rows: $n of 5 in"
[ "$n" -ge 5 ] && exit 0
$G/tt-project/harness/bin/ttp detach --check $RUN/score951ra.rc $RUN/score951rb.rc
[ $? -eq 1 ] && exit 1
exit 0
