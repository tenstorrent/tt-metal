#!/bin/bash
# task 1422: VBench after each measured stage. Waits for the post watch's post-<stage>.done, runs
# score1422.sh (fasth3-score --list: 4 places on blx04, more clips go to exabox by themselves), then
# rewrites the table. Ends after the stage "all" is scored. Started with ttp detach.
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1422; R=/home/smarton/fasth3/private/fast-vs-full
PY=${T1422_PY:-python3}
mkdir -p $R/vb $R/log
while :; do
  for st in srv v1n off all; do
    if [ -e $R/log/post-$st.done ] && [ ! -e $R/vb/scored-$st ]; then
      bash $D/score1422.sh >> $R/log/score.log 2>&1 </dev/null; rc=$?
      $T/harness/bin/fasth3-cpu $PY -I $D/table1422.py > $R/log/table.log 2>&1 </dev/null
      n=$(grep -l '^VB ' $R/vb/*.log 2>/dev/null | wc -l)
      echo "rc $rc, $n logs with a VB line, $(TZ=America/Los_Angeles date '+%F %T %Z')" > $R/vb/scored-$st
      $T/harness/bin/ttp progress report result --key "score.$st" "task #1422 VBench after $st: $n logs with a VB line under $R/vb (rc $rc); block in TABLE.txt" > /dev/null 2>&1 || true
    fi
  done
  [ -e $R/vb/scored-all ] && exit 0
  sleep 60
done
