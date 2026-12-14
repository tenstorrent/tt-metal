#!/bin/bash
# Task 1854 retry_when: exit 0 once both copies from yyz2-d35u02 have ended, 1 while one still runs.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7232
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
for j in copy-mid copy-extra; do
  "$T" detach --check "$R/$j.rc" > /dev/null 2>&1 || { echo "t1854: waiting on the copies from yyz2-d35u02 (copy-mid, copy-extra)"; exit 1; }
done
echo "t1854: both copies have ended"
