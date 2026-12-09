#!/bin/bash
# FastH3 task 1594: the probe of the wait for Quad's work on chip 05:00.0 of yyz2-d26u08 (the hand-off's retry_when).
# Read-only; it starts no job.
#   gate1594.sh        exit 0 once the box's change ledger has an entry of Quad's above the last one we read (the id
#                      in $D/gate.ledger, 8532 when absent) that names a RESULT of the chip work (05:00.0, vdd_min,
#                      NOC, tray 1 or DIIM-915 together with pass, fail, kept, rolled back, flagged, repair, swap ...;
#                      an entry that only opens a run dir or names a test task is not one: coordinator, 04:52 EST
#                      12-09), or once the deadline is over. The wait's on_pass_cmd is end1594.sh.
#   gate1594.sh ids    prints those entries' ids (empty: none); exit 0.
#   gate1594.sh fixed  exit 0 only once such an entry says the chip passes or its board was swapped; no deadline.
#   gate1594.sh free   exit 0 once the lock yyz2-d26u08 is free and no live stream holds the box (ttp occupancy):
#                      the probe before the proof jobs, used only after Quad says its NOC tests pass.
# Not yet: one constant line and exit 1; what each read saw goes to $D/gate.log.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d26u08
D=${T1594_D:-/home/smarton/fasth3/data/t1594}; TTP=${T1594_TTP:-$P/harness/bin/ttp}
DEADLINE=${T1594_GATE_DEADLINE:-1796826730}   # 09:32 EST 12-09
now() { TZ=America/Toronto date '+%m-%d %H:%M EST'; }
if [ "${1:-}" = free ]; then
  timeout 20 $TTP lock --probe $BOX > /dev/null 2>&1; lk=$?
  timeout 30 $TTP occupancy $BOX --step test > /dev/null 2>&1; oc=$?
  echo "$(now) free: lock_rc=$lk occupancy_rc=$oc" >> $D/gate.log
  [ $lk = 0 ] && [ $oc = 0 ] && { echo "t1594 gate: the lock $BOX is free and no stream holds the box"; exit 0; }
  echo "t1594 gate: waiting for a free lock on $BOX"; exit 1
fi
LAST=${T1594_GATE_LEDGER:-$(cat $D/gate.ledger 2> /dev/null || echo 8532)}
case $LAST in ''|*[!0-9]*) LAST=8532 ;; esac
WORDS='pass|fail|kept|roll|flag|repair|swap|replac|settled|error|clean'; NEG='^$'
# fixed: only an entry that says the chip passes or the board was swapped (after Quad's result 8687: 760-800 mV, none
# clean, repair); no deadline. The follow-up's wait.
if [ "${1:-}" = fixed ]; then WORDS='passes|passed|swapped|replaced|repaired|new board'; NEG='none clean|not pass|no pass|fail'; DEADLINE=9999999999; fi
new=$(timeout 20 $TTP machines change list --all $BOX 2> /dev/null \
  | awk -v box="$BOX:" -v last="$LAST" -v words="$WORDS" -v neg="$NEG" '/^#[0-9]+ / { id = substr($1, 2) + 0; l = tolower($0)
      if ($2 != box || id <= last || l !~ /\(by quad/) next
      sub(/; undo:.*/, "", l)   # an undo command (--rollback) is no result
      if (l ~ /05:00\.0|vdd_min|noc|tray 1|diim-915/ && l ~ words && l !~ neg) ids = ids " " id } END { print ids }')
[ "${1:-}" = ids ] && { echo "$new"; exit 0; }
echo "$(now) ledger_above_$LAST=${new:- none}" >> $D/gate.log
if [ "$(date +%s)" -ge "$DEADLINE" ]; then
  echo "t1594 gate: the deadline (09:32 EST 12-09) is over; Quad's result entries above $LAST on the chip work:${new:- none}"
  exit 0
fi
if [ -n "$new" ]; then
  echo "t1594 gate: pass, Quad's ledger entries above $LAST name a result of the chip work on $BOX:$new"
  exit 0
fi
[ "${1:-}" = fixed ] && { echo "t1594 gate: waiting for a change-ledger entry of Quad's that says chip 05:00.0 of yyz2-d26u08 passes or its board was swapped"; exit 1; }
echo "t1594 gate: waiting for a change-ledger entry of Quad's with a result of its test on chip 05:00.0 of yyz2-d26u08 (or 09:32 EST 12-09)"
exit 1
