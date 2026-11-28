#!/usr/bin/env bash
# t903 host bench under the host's load as it is: writes host_bench.log beside this script.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project/t903
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
{
  for waves in 8 13; do
    for arm in old new old new; do
      /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu "$PY" "$T/host_bench.py" "$arm" "$waves" 6
    done
  done
  echo BENCH_DONE
} > "$T/host_bench.log" 2>&1
