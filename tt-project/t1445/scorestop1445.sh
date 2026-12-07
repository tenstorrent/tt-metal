#!/bin/bash
# Task #1445 (order o591, 14:49 PST 12-07: no VBench scoring starts on blx04): end this task's scoring list
# (score1445, detached in run 5297) as soon as the clip it scores now has its score, so that no further clip
# scores on blx04. The running scoring process is never signalled before that: its clip ends by itself.
# The list's other rows stay with its exabox job (262544, waiting in Slurm's queue) or a later off-blx04 route.
#   scorestop1445.sh <pid of the running scoring process> <its log>
P=/home/smarton/fasth3/tt-metal/tt-project
RC=$P/state/runs/5297/score1445.rc; pid=${1:?scoring pid}; log=${2:?its log}
say() { echo "[scorestop] $(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
[ -e $RC ] && { say "score1445 already ended (rc $(head -c 8 $RC))"; exit 0; }
say "ttp sees: $($P/harness/bin/ttp detach --list 2>&1 | grep -a score1445 | head -c 200)"
end=$(( $(date +%s) + 3600 ))
while [ -d /proc/$pid ] && ! grep -qs '^VB ' "$log"; do
    [ "$(date +%s)" -ge $end ] && { say "1 h without the clip's end: nothing stopped"; exit 3; }
    sleep 0.5
done
say "the running clip ended ($(grep -c '^VB ' "$log") VB line in its log): stopping the list"
$P/harness/bin/ttp detach --stop $RC --why "order o591: no VBench scoring starts on blx04; its running clip has ended, the rest waits for an off-blx04 route"
rc=$?
say "ttp detach --stop ended rc $rc; list rc file: $(head -c 8 $RC 2>/dev/null || echo none)"
exit $rc
