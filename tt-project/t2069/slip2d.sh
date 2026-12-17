#!/bin/bash
# Task 2069 step 2d, model-free: one note at 16:15 PST and one at 17:15 PST if the rows are not there yet.
Q=/home/smarton/fasth3/data/t2069; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
LOG=${1:?detach log of the chain}
for at in 16:15 17:15; do
  T=$(TZ=America/Los_Angeles date -d "$at" +%s)
  while [ "$(date +%s)" -lt "$T" ]; do [ -e $Q/post2d.done ] && exit 0; sleep 30; done
  [ -e $Q/post2d.done ] && exit 0
  n=$(ls $Q/out/hold1/*-s4[234].json 2>/dev/null | wc -l)
  if [ -e $Q/out/hold1/complete-hold1 ]; then what="the job has run, its rows are being computed"
  elif [ "$n" -gt 0 ]; then what="the job is running or being sent again, $n of 9 clips on disk"
  else what="the job has not started: $(tail -n 1 "$LOG" | cut -c1-170)"; fi
  $TTP note "t2069 step 2d (sound-hold key, seeds 42-44) slips past $at PST: $what. Rows and listening copies follow about 25 min after the job starts on blx04; nothing bypasses the users-first check." >/dev/null 2>&1
done
exit 0
