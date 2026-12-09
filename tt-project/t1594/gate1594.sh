#!/bin/bash
# FastH3 task 1594: the probe of the wait for Quad's chip work on yyz2-d26u08 (the hand-off's retry_when). Read-only.
# Exit 0 (pass) once the lock yyz2-d26u08 is free, no live stream holds the box (ttp occupancy) and Quad's work has moved: Quad task 15473 has ended, or the box's
# change ledger has an entry above 8501 that names vdd_min or Gen4 (the auto-workaround's own change). After the
# deadline it passes whatever the state, so reproof1594.sh runs and a worker is woken if the box is still held.
# Not yet: one constant line and exit 1; what each read saw goes to $D/gate.log.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d26u08
D=${T1594_D:-/home/smarton/fasth3/data/t1594}; TTP=${T1594_TTP:-$P/harness/bin/ttp}
DEADLINE=${T1594_GATE_DEADLINE:-1796826730}   # 09:32 EST 12-09, six hours after the hand-off of run 6119
st=$(timeout 20 $TTP task Quad show 15473 --json 2> /dev/null \
  | python3 -c 'import json, sys; print(json.load(sys.stdin).get("status") or "unread")' 2> /dev/null) || st=unread
led=$(timeout 20 $TTP machines change list --all $BOX 2> /dev/null \
  | awk -v box="$BOX:" '/^#[0-9]+ / { id = substr($1, 2) + 0; if ($2 == box && id > 8501 && tolower($0) ~ /vdd_min|gen4/) n++ } END { print n + 0 }')
timeout 20 $TTP lock --probe $BOX > /dev/null 2>&1; lk=$?
timeout 30 $TTP occupancy $BOX --step test > /dev/null 2>&1; oc=$?
echo "$(TZ=America/Toronto date '+%m-%d %H:%M EST') quad15473=${st:-unread} ledger_above_8501=${led:-0} lock_rc=$lk occupancy_rc=$oc" >> $D/gate.log
if [ "$(date +%s)" -ge "$DEADLINE" ]; then
  echo "t1594 gate: the deadline is over (Quad task 15473 ${st:-unread}, ${led:-0} ledger entries, lock rc $lk): the re-proof step decides"
  exit 0
fi
case ${st:-unread} in done|failed|blocked|cancelled|canceled|needs_review|shelved) ended=1 ;; *) ended=0 ;; esac
if [ $lk = 0 ] && [ $oc = 0 ] && { [ $ended = 1 ] || [ "${led:-0}" -gt 0 ]; }; then
  echo "t1594 gate: pass (Quad task 15473 $st, ${led:-0} ledger entries above 8501 name vdd_min or Gen4, the lock is free)"
  exit 0
fi
echo "t1594 gate: waiting for Quad task 15473's chip work on yyz2-d26u08 and a free lock"
exit 1
