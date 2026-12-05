#!/bin/bash
# follow1352.sh <chain a's .rc>: the resume of task 1352's one planned job, with no model run in between.
# Waits for chain a (jobs 994 and 006) and its post steps to end. If the plan's clips are then all kept ($SRC/done), or
# chain a's last job did not end by the clock (exit 7) or a preempt, or that job kept no clip at all, it does nothing and
# says why. Else it runs chain b: ONE more 600 s job (the task's third and last, T1352_CAP=3) with the same plan; the
# driver skips the kept clips, so this renders only what is missing. No new arm.
set -u
D=$(cd "$(dirname "$0")" && pwd); SRC=/home/smarton/fasth3/data/t1352/out/v1tm025
RC=${1:?rc file of chain a}
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
while [ ! -e "$RC" ]; do sleep 30; done
kept=$(ls $SRC/v1tm025-*.json 2>/dev/null | grep -c . || true)
last=$(grep -P '\tend\t' $D/a.state 2>/dev/null | tail -1 | tr '\t' ' ')
echo "[follow] $(now) chain a ended (rc $(cat $RC 2>/dev/null)); kept records $kept; last job line: $last; marks: $(cd $SRC && ls done stopped 2>/dev/null | tr '\n' ' ')"
if [ -e $SRC/done ]; then echo "[follow] plan kept: nothing to resume"; exit 0; fi
case "$last" in *" 7" | *preempted* | *killed*) ;; *) echo "[follow] the last job did not end by the clock or a preempt: no resume, a model run reads it"; exit 0 ;; esac
[ "$kept" -gt 0 ] || { echo "[follow] no clip kept by two jobs: no resume, a model run reads it"; exit 0; }
echo "[follow] $(now) plan clips missing: chain b renders the rest (one job)"
T1352_CAP=3 bash $D/chain1352.sh b v1tm025 "$(cat $D/PLAN.txt)" "$(cat $D/OPT.txt)" 1
echo "[follow] $(now) chain b ended: $(tail -1 $D/b.state 2>/dev/null | tr '\t' ' '); marks: $(cd $SRC && ls done stopped 2>/dev/null | tr '\n' ' ')"
exit 0
