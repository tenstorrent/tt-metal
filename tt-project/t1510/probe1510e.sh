#!/bin/bash
# retry_when of task 1510: passes once `ttp checks` can run (the spill host answers, or blx04's load is under the gate).
# Prints the same line on every not-yet, so the wake gate skips it.
cd /home/smarton/fasth3/tt-metal || exit 1
if ssh -o BatchMode=yes -o ConnectTimeout=10 yyz2-d26u02 true >/dev/null 2>&1 \
   && tt-project/harness/bin/fasth3-checks-spill-pre yyz2-d26u02 >/dev/null 2>&1; then
  echo "ready: the spill host yyz2-d26u02 takes checks"
  exit 0
fi
if awk '{exit !($1 < 26 && $2 < 28)}' /proc/loadavg; then
  echo "ready: blx04's load is under the checks gate"
  exit 0
fi
echo "waiting: the checks spill host yyz2-d26u02 is not reachable and blx04's load is above the checks gate"
exit 1
