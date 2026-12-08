#!/bin/bash
# on_pass_cmd of task 1525's waiting hand-off (run 5869): the daemon runs it model-free from the project root
# once `fasth3-score-bean up` passes. It scores the one missing VBench row (S, seed 45) through fasth3-score
# with no route option (vb1525.sh, which also rebuilds TABLE.txt in both folders), then fin1525.py patches
# PROPOSAL.md and writes the task's done hand-off to $TTP_RESULT. Any non-zero exit wakes the task.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
[ -n "${TTP_RESULT:-}" ] || { echo "fin1525: TTP_RESULT is not set (the daemon sets it for an on_pass_cmd)"; exit 2; }
bash tt-project/t1525/vb1525.sh
rc=$?
[ "$rc" -eq 0 ] || { echo "fin1525: vb1525.sh exited $rc (75: no scoring route; the row is still missing)"; exit "$rc"; }
python3 tt-project/t1525/fin1525.py "$TTP_RESULT"
