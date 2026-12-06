#!/bin/bash
# Task 1380: the 13 dynamic_degree clips that exabox jobs 259280 (18 at once, 24 min) and 259306 (16 at
# once, 30 min: the clips need 1723-1757 s that way) left unscored, as one list a shape (at most 5 clips,
# $BT/<shape>/vb/list-dd3.txt) through `fasth3-score --exabox --list`: each call is one Slurm job of 30 min.
# Start order st31, st4, ero4: the first takes the idle node, the second queues behind it, the third goes
# behind the other node's running job, which ends sooner (so the scores come st31, ero4, st4, as ordered at
# 22:19 PST 12-05). Each call starts once the one before has its job id (or after 4 min).
# Exit 0: every call ended 0. 1: a call failed (see $BT/<shape>/vb/score-dd3.log). Scored clips are skipped,
# so the same command resumes after a kill.
R=/home/smarton/fasth3/tt-metal
BT=/home/smarton/fasth3/private/blur-textonly
cd "$R" || exit 2
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
pids=()
for s in st31 st4 ero4; do
  L=$BT/$s/vb/list-dd3.txt; log=$BT/$s/vb/score-dd3.log
  [ -s "$L" ] || continue
  tt-project/harness/bin/fasth3-score --exabox --list "$L" > "$log" 2>&1 &
  pids+=("$!:$s")
  echo "$(now) $s: call started (pid $!)"
  for _ in $(seq 48); do grep -q -E 'exabox job=|left for blx04|adopting' "$log" && break; sleep 5; done
  echo "$(now) $s: $(grep -m1 -E 'exabox job=|left for blx04|adopting' "$log" | cut -c1-200)"
done
rc=0
for p in "${pids[@]}"; do
  wait "${p%%:*}"; r=$?
  echo "$(now) ${p##*:}: call ended rc=$r"
  [ "$r" = 0 ] || rc=1
done
exit $rc
