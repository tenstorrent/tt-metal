#!/bin/bash
# Usage: CASES=<cases.jsonl> OUT=<dir> TEST=<gtest name> sweep.sh [index file]
# Runs every case (or the indices listed in the file) on the simulator, JOBS at a time.
set -u
if [ $# -ge 1 ]; then idx=$(cat "$1"); else idx=$(seq 0 $(( $(wc -l < "$CASES") - 1 ))); fi
echo "$idx" | xargs -P "${JOBS:-8}" -n 1 "$(dirname "$0")/run_case.sh"
python3 "$(dirname "$0")/summarize.py" "$OUT"
