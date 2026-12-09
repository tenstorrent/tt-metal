#!/bin/bash
# post1591.sh [label ...]: task 1591's rows of both labels (default t1591-hfT3 t1591-hfP3), then both VERDICT lines.
# CPU only. Run it WITHOUT fasth3-cpu: post1591.py runs each heavy step as its own fasth3-cpu command, one at a time.
# Tables: /home/smarton/fasth3/data/t1591/rows-<label>.txt and .json (T1591_OUT moves them).
# Exit 0 only if both labels were measured in full (post1591.py's exit 0, whatever the verdicts say).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
OUT=${T1591_OUT:-/home/smarton/fasth3/data/t1591}
[ $# -gt 0 ] || set -- t1591-hfT3 t1591-hfP3
rc=0
for L in "$@"; do
  echo "== $L"
  "$PY" "$HERE/post1591.py" "$L"
  r=$?
  [ $r -eq 0 ] || { echo "post1591.sh: $L: post1591.py exit $r (1 inputs missing, 2 a measure step failed)"; rc=1; }
done
echo "== verdicts"
for L in "$@"; do
  grep -h '^VERDICT ' "$OUT/rows-$L.txt" 2>/dev/null || { echo "VERDICT $L incomplete: no table written"; rc=1; }
done
exit $rc
