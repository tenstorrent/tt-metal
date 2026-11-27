#!/usr/bin/env bash
# t864 host bench: bench.sh <tag> <temporal source file>; writes bench-<tag>.log beside this script.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project/t864
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t864
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
tag=$1 src=$2
{
  for path in stream batch; do
    for chunks in 9 14; do
      /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu "$PY" "$T/join_bench.py" "$src" \
        "$W/models/tt_dit/utils/host_buffers.py" "$chunks" 12 "$path" 1.0
    done
  done
  echo BENCH_DONE
} > "$T/bench-$tag.log" 2>&1
