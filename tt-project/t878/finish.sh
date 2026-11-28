#!/bin/bash
# Task 878: the wait's on_pass_cmd, run once rmtrees.sh has ended. Commits the tree removal record and writes
# the final hand-off (done) to $TTP_RESULT, so no model run is needed for it.
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/t878
[ -n "$TTP_RESULT" ] || { echo "finish.sh: TTP_RESULT is not set" >&2; exit 2; }
[ -s $T/trees-removed.txt ] || { echo "finish.sh: $T/trees-removed.txt is missing or empty" >&2; exit 2; }
paths=$T/trees-removed.txt; [ ! -e $T/rmtrees.done ] || paths="$paths $T/rmtrees.done"
committed=committed
tt-project/harness/bin/tp-commit $'tt-project: t878 record of the exabox trees removed\n\nCo-Authored-By: Claude <noreply@anthropic.com>' $paths >&2 \
  || { committed=uncommitted; echo "finish.sh: tp-commit failed" >&2; }
json=$(/usr/bin/python3 $T/final878.py $T/trees-removed.txt $committed) && [ -n "$json" ] \
  || { echo "finish.sh: final878.py failed" >&2; exit 2; }
printf '%s\n' "$json" > "$TTP_RESULT"
