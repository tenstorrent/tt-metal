#!/bin/bash
# Task 1409: the CPU post step of blx04 label mys (RULE-H4X.txt). One process at a time through fasth3-cpu.
#   post1409.sh STAGE...     stages of measure1409.py: export orbit near pairs judge facerows
set -eu
T=$(cd "$(dirname "$0")" && pwd)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
for st in "$@"; do
  echo "== $st $(date +%H:%M:%S)"
  "$CPU" "$PY" -I -B "$T/measure1409.py" "$st"
done
