#!/bin/bash
# Task #1150: build what the page needs from the clips that exist (pairs, stills, method.py numbers, index, table).
# One CPU batch through fasth3-cpu; rerun any time, finished parts are skipped.
set -u
ROOT=/home/smarton/fasth3/tt-metal
PY=$ROOT/python_env/bin/python
TMP=/home/smarton/fasth3/data/t1150/tmp
mkdir -p "$TMP"
cd "$TMP" || exit 1
rc=0
for step in "$@"; do
    # shellcheck disable=SC2086
    "$ROOT/tt-project/harness/bin/fasth3-cpu" "$PY" -I -B "$ROOT/tt-project/t1150/post1150.py" $step || rc=$?
done
exit $rc
