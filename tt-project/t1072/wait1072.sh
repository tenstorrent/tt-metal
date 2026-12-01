#!/bin/bash
# t1072 retry_when (read-only): 0 once the landing script stopped without landing, or once the device chain, the
# landing and the quality stages have all ended; 1 while they run.
#   wait1072.sh <run folder>
d=${1:?run folder}; T=$(cd "$(dirname "$0")" && pwd)
if [ -e $d/land1072.rc ] && [ "$(tr -d '[:space:]' < $d/land1072.rc)" != 0 ]; then
  echo "t1072: the landing script stopped without landing (exit $(tr -d '[:space:]' < $d/land1072.rc)): $(tail -1 $d/land1072.log 2>/dev/null)"; exit 0; fi
rc=0; /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check $d/chain1072.rc $d/land1072.rc $d/after1072b.rc > /dev/null 2>&1 || rc=$?
if [ $rc = 1 ]; then
  echo "t1072: waits on the blx04 jobs ($(tail -1 $T/chain1072.results 2>/dev/null || echo 'job 809 not ended')), then on scoring ($(grep '^== ' $d/after1072b.log 2>/dev/null | tail -1))"; exit 1; fi
echo "t1072: the device chain, the landing and the quality stages ended (detach check $rc)"; exit 0
