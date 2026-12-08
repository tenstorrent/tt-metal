#!/bin/bash
# vb1525.sh: score the nine clips of task 1525 through fasth3-score (exit 75: no scoring route yet, the detach
# retries it), then rebuild the per-seed table, which prints the verdict by RULE-1509. No scoring on blx04.
set -u
cd /home/smarton/fasth3/tt-metal
POST=/home/smarton/fasth3/data/t1525/post-sc1
tt-project/harness/bin/fasth3-score --list "$POST/vb/list"
rc=$?
[ "$rc" -eq 0 ] || exit "$rc"
{ cat tt-project/t1525/TABLE-HEAD.txt; python3 tt-project/t1525/table1525.py "$POST" /home/smarton/fasth3/data/t1525/out; } > "$POST/TABLE.txt.new" && mv "$POST/TABLE.txt.new" "$POST/TABLE.txt" && cp "$POST/TABLE.txt" /home/smarton/fasth3/private/flash/background-text/TABLE.txt
grep -n "^VERDICT" "$POST/TABLE.txt"
