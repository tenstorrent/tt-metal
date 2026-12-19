#!/bin/bash
# devjob.sh NAME TIMEOUT_S STALL_S -- CMD...
# LANE env: all (default: the whole QB2, both cards), a (card A = chips 0,1), b (card B = chips 2,3), card (whichever
# card is free first). Lanes a/b/card export TT_VISIBLE_DEVICES and NEMOCHONK_MESH=1x2 so a test opens only that card
# (tt/common.open_mesh honours NEMOCHONK_MESH); two card jobs run at once, an "all" job waits for both cards.
# Note: replace this file only atomically (write a copy, then mv): running instances read the script lazily.
# Runs one device job at a time on the QB2 (global flock), with a timeout and a hang watchdog
# (no new output for STALL_S seconds -> tt-triage dump, kill). After an unclean exit
# (signal, timeout, stall, or TT_THROW/TT_FATAL in the log) resets the boards (tt-smi -r) and waits 60 s.
# Every job appends one line to $JOBLOG (name, commit, start, end, rc, log path).
# Output goes to $LOGDIR/NAME.<ts>.log and is also tee'd to stdout.
set -u
NAME=$1; TMO=$2; STALL=$3; shift 3; [ "${1:-}" = "--" ] && shift
RUNDIR=/home/ttuser/bringup-nemochonk-claude/runs/nemochonk-claude
LOCK=$RUNDIR/devjob.lock          # whole-QB2 lock: exclusive for LANE=all, shared for card lanes
LOCKA=$RUNDIR/devjob.cardA.lock
LOCKB=$RUNDIR/devjob.cardB.lock
LANE=${LANE:-all}
JOBLOG=${JOBLOG:-$RUNDIR/devjobs.log}
LOGDIR=${LOGDIR:-$RUNDIR/joblogs}
mkdir -p "$LOGDIR"
TS=$(date -u +%Y%m%dT%H%M%SZ)
LOG=$LOGDIR/$NAME.$TS.log
# the commit that runs: the snapshot worktree snapjob cd'd into ($SNAP), else the main checkout
COMMIT=$(git -C "${SNAP:-/home/ttuser/bringup-nemochonk-claude/tt-metal}" rev-parse --short HEAD 2>/dev/null)
exec 6>"$RUNDIR/devjob.gate.lock"; exec 7>"$LOCK"; exec 8>"$LOCKA"; exec 9>"$LOCKB"
# gate: an "all" job holds the gate while it waits for the exclusive whole-board lock, so card jobs cannot starve it
echo "[devjob] waiting for device lock ($NAME, lane $LANE)" >&2
case $LANE in
  all) flock 6; flock 7; flock 8; flock 9; flock -u 6; DEVS="0 1 2 3";;
  a) flock 6; flock -s 7; flock -u 6; flock 8; DEVS="0 1";;
  b) flock 6; flock -s 7; flock -u 6; flock 9; DEVS="2 3";;
  card) flock 6; flock -s 7; flock -u 6; while :; do
          if flock -n 8; then LANE=a; DEVS="0 1"; break; fi
          if flock -n 9; then LANE=b; DEVS="2 3"; break; fi
          sleep 5
        done;;
  *) echo "bad LANE $LANE" >&2; exit 2;;
esac
NODES=$(for d in $DEVS; do echo /dev/tenstorrent/$d; done)
if [ "$LANE" != all ]; then
  export TT_VISIBLE_DEVICES=$(echo $DEVS | tr ' ' ','); export NEMOCHONK_MESH=1x2
fi
# a card-only reset leaves the links between the two cards unusable for ring collectives (all_reduce hung in jobs
# model_prefill2/3 and dbg_allreduce until a whole-board reset): card resets leave a flag, the next whole-board
# job resets all four chips first
NEEDFULL=$RUNDIR/devjob.need_full_reset
if [ "$LANE" = all ] && [ -e "$NEEDFULL" ]; then
  echo "[devjob] card-only reset happened earlier: whole-board tt-smi -r, wait 60 s" >&2
  tt-smi -r >/dev/null 2>&1; sleep 60; rm -f "$NEEDFULL"
fi
# host page cache: drop the weight cache before a whole-board job (tools/drop_cache.py: model loads' refault stalls
# pushed memory pressure toward systemd-oomd's 50 % kill line)
if [ "$LANE" = all ]; then
  python3 -I "$(dirname "$0")/drop_cache.py" /home/ttuser/bringup-nemochonk-claude/cache >&2 || true
fi
START=$(date -u +%FT%TZ)
echo "[devjob] start $NAME at $START commit $COMMIT lane $LANE log $LOG" >&2
# never start on busy boards (someone else's process)
# holders of the device nodes: lsof takes minutes on this host (k3s/weka mounts), a /proc scan takes ~0.1 s
holders() { local pat=""; for n in $NODES; do pat="$pat -o -lname $n"; done
  find /proc/[0-9]*/fd -maxdepth 1 \( ${pat# -o } \) 2>/dev/null | cut -d/ -f3 | sort -u; }
if [ -n "$(holders)" ]; then
  echo "[devjob] boards busy:" >&2; for p in $(holders); do ps -o pid,user,args -p $p | tail -1 >&2; done
  echo "$NAME $COMMIT $START $(date -u +%FT%TZ) rc=BUSY $LOG" >> "$JOBLOG"; exit 75
fi
PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 setsid bash -c "$(printf '%q ' "$@")" > "$LOG" 2>&1 &
PID=$!
tail -n +1 -f "$LOG" --pid=$PID &
TAILPID=$!
RC=; WHY=
T0=$(date +%s)
while kill -0 $PID 2>/dev/null; do
  sleep 5
  NOW=$(date +%s)
  LAST=$(stat -c %Y "$LOG")
  if [ $((NOW-T0)) -gt "$TMO" ]; then WHY=timeout; break; fi
  if [ $((NOW-LAST)) -gt "$STALL" ]; then WHY=stall; break; fi
done
if [ -n "$WHY" ]; then
  echo "[devjob] $WHY: triage + kill" | tee -a "$LOG" >&2
  # device state first (tt-triage: dispatch/kernel/core status), then the Python stacks of the job (SIGABRT ->
  # faulthandler prints every thread's traceback into the log)
  timeout 300 python "$TT_METAL_HOME/tools/tt-triage.py" --disable-progress >> "$LOG.triage" 2>&1 || true
  for p in $(pgrep -g $PID python); do kill -ABRT $p 2>/dev/null; done; sleep 5
  kill -TERM -- -$PID 2>/dev/null; sleep 10; kill -KILL -- -$PID 2>/dev/null
  wait $PID 2>/dev/null; RC=$WHY
else
  wait $PID; RC=$?
fi
kill $TAILPID 2>/dev/null
# unclean = killed (timeout/stall), died on a signal (rc > 128), or a device-side throw/fatal/crash in the log;
# a plain Python failure (rc 1) after a clean device close needs no reset (device-jobs skill)
UNCLEAN=0
case "$RC" in timeout|stall) UNCLEAN=1;; esac
[ "$RC" -gt 128 ] 2>/dev/null && UNCLEAN=1
grep -q "TT_THROW\|TT_FATAL\|Segmentation fault\|core dumped" "$LOG" && UNCLEAN=1
if [ "$UNCLEAN" = 1 ]; then
  # wait for our processes to release the boards
  for i in $(seq 1 30); do [ -n "$(holders)" ] || break; sleep 2; done
  if true; then
    echo "[devjob] unclean exit (rc=$RC): tt-smi -r, wait 60 s" | tee -a "$LOG" >&2
    if [ "$LANE" = all ]; then tt-smi -r >> "$LOG" 2>&1; else TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES tt-smi -r >> "$LOG" 2>&1; touch "$NEEDFULL"; fi
    sleep 60
  fi
fi
END=$(date -u +%FT%TZ)
echo "$NAME $COMMIT $START $END rc=$RC lane=$LANE $LOG" >> "$JOBLOG"
echo "[devjob] end $NAME rc=$RC" >&2
[ "$RC" = "0" ] && exit 0 || exit 1
