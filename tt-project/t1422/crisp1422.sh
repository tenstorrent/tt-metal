#!/bin/bash
# t1422: thin-line measure (sharp-chili crisp.py version 2, read-only) on the raw exports of this task's arms.
# usage: crisp1422.sh OUT.jsonl LABEL...   (label = clip name without -raw.mp4)
set -u
R=/home/smarton/fasth3/private/fast-vs-full
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
P=/home/smarton/chat-run/chili/ex4-first.jpg
out=$1; shift
args=()
for l in "$@"; do
  [ -s "$R/clips/$l-raw.mp4" ] || { echo "crisp1422: no clip $l" >&2; continue; }
  args+=("$l=$R/clips/$l-raw.mp4")
done
OMP_NUM_THREADS=4 exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu \
  $PY -I /home/smarton/fasth3/private/sharp-chili/crisp.py $P "$out" "${args[@]}"
