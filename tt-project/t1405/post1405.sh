#!/bin/bash
# post1405.sh <label> [--fg]: the CPU post step of a chain's clips (post1405.py; for c3 also the orbit scene's measures and the
# start of the motion scores, post1405c.sh). e2 and m3 go to the background at once, so the next chain's submit is not held;
# c3 runs here. Runs wait for each other on fasth3-cpu's own lock. Safe to run again: what is on disk is skipped.
set -u
D=$(cd "$(dirname "$0")" && pwd)
L=${1:?label}
if [ "${2:-}" != --fg ] && [ "$L" != c3 ]; then
  nohup setsid bash "$D/post1405.sh" "$L" --fg > "$D/post-$L.log" 2>&1 < /dev/null &
  exit 0
fi
exec 8>&-
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
rm -f "$D/post-$L.done"
"$CPU" "$PY" -I "$D/post1405.py" "$L" > "$D/post-$L.out.tmp" 2>> "$D/post-$L.err" < /dev/null; rc=$?
mv "$D/post-$L.out.tmp" "$D/post-$L.out"
if [ "$L" = c3 ] && [ -f "$D/post1405c.sh" ]; then
  bash "$D/post1405c.sh" >> "$D/post-c3c.log" 2>&1 < /dev/null || rc=$((rc + 10))
fi
echo $rc > "$D/post-$L.done"
ttp progress report result --key "post.$L" "post step of $L ended rc $rc: $(tail -1 "$D/post-$L.out" | cut -c1-200)" > /dev/null 2>&1 || true
exit $rc
