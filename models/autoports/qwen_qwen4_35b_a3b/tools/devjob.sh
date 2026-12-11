#!/bin/bash
# devjob.sh NAME TIMEOUT_S CMD... : run one device job under the board lock.
#  - flock on /home/ubuntu/bringup/devjob.lock (one device job at a time across all agents)
#  - a job that stopped a hung device itself (e.g. a server stopped after a stall) prints DEVJOB_UNCLEAN so the boards get reset
#  - per-job timeout; hang watchdog: no new output in the log for HANG_S (default 600) -> kill
#  - unclean exit (signal/timeout/TT_THROW/TT_FATAL in log) -> tt-smi -r, wait 60 s
#  - one line per job in /home/ubuntu/bringup/devjobs.log (name, start, end, rc, commit, log)
NAME=$1; TO=$2; shift 2
DJD=${DEVJOB_DIR:-/home/ubuntu/bringup}   # lock / job log / logs (another host: set DEVJOB_DIR)
LOCK=$DJD/devjob.lock; JL=$DJD/devjobs.log
LOGDIR=$DJD/devlogs; mkdir -p $LOGDIR
LOG=$LOGDIR/$(date -u +%Y%m%dT%H%M%S)_$NAME.log
HANG_S=${HANG_S:-600}
exec 9>$LOCK
echo "[devjob] waiting for board lock ($NAME)" >&2
# PRIO=1 (critical-path jobs, assigned by the coordinator): registered in $PD; a non-priority job that gets the lock
# while a live priority job waits hands the lock back and retries.
PD=$DJD/devjob.prio.d; mkdir -p $PD
[ "${PRIO:-0}" = 1 ] && echo $$ > $PD/$$
# aging: flock is not FIFO, so a non-priority job waiting longer than AGE_S (default 3600) becomes a priority job
W0=$(date +%s); AGED=0
while true; do
  # timed wait, so a waiter that keeps losing the (non-FIFO) lock still re-checks its age
  if ! flock -w 60 9; then
    if [ "${PRIO:-0}" != 1 ] && [ $AGED = 0 ] && [ $(( $(date +%s) - W0 )) -gt ${AGE_S:-3600} ]; then AGED=1; echo $$ > $PD/$$; echo "[devjob] aged into priority ($NAME)" >&2; fi
    continue
  fi
  # priority waiters go oldest-registered first (flock alone is not FIFO): yield to an older live priority file
  if [ "${PRIO:-0}" = 1 ] || [ $AGED = 1 ]; then
    older=0; for f in $PD/*; do [ -e "$f" ] || continue; p=$(basename $f); [ "$p" = $$ ] && continue
      kill -0 "$p" 2>/dev/null || { rm -f "$f"; continue; }; [ "$f" -ot "$PD/$$" ] && older=1; done
    [ $older = 0 ] && break
    flock -u 9; sleep 3; continue
  fi
  if [ $AGED = 0 ] && [ $(( $(date +%s) - W0 )) -gt ${AGE_S:-3600} ]; then AGED=1; echo $$ > $PD/$$; echo "[devjob] aged into priority ($NAME)" >&2; flock -u 9; continue; fi
  live=0; for f in $PD/*; do [ -e "$f" ] || continue; kill -0 "$(basename $f)" 2>/dev/null && live=1 || rm -f "$f"; done
  [ $live = 0 ] && break
  flock -u 9; sleep 3
done
rm -f $PD/$$
LOCKED=$(date -u +%T)
# pre-commit stashes unstaged edits of the whole shared tree while its hooks run: wait until no commit is in progress
# (git holds .git/index.lock while the hooks run), at most 60 s, so the job does not import or JIT-compile a
# half-stashed tree. (Not pgrep: other agents' shell command lines mention pre-commit and matched falsely.)
# DEVJOB_REPO: a git worktree of the checkout (per-agent branch); its HEAD is what SNAPSHOT=1 exports
REPO=${DEVJOB_REPO:-/home/ubuntu/bringup/tt-metal}
for i in $(seq 1 60); do
  if [ -e $REPO/.git/index.lock ]; then sleep 1; else break; fi
done
# SNAPSHOT=1: run from a frozen export of the model folder at HEAD (immune to other agents' staged / stashed edits):
# cwd = snapshot root and PYTHONPATH first, so `python -m models.autoports...` and relative paths resolve there.
if [ "${SNAPSHOT:-0}" = 1 ]; then
  REV=$(git -C $REPO rev-parse --short HEAD); SNAP=/home/ubuntu/bringup/snapshots/$REV
  if [ ! -d $SNAP/models ]; then mkdir -p $SNAP.tmp && git -C $REPO archive HEAD models/autoports/qwen_qwen4_35b_a3b | tar -x -C $SNAP.tmp \
    && touch $SNAP.tmp/models/__init__.py $SNAP.tmp/models/autoports/__init__.py \
    && ln -sfn /home/ubuntu/bringup/tt-metal/models/autoports/qwen_qwen4_35b_a3b/reference/data $SNAP.tmp/models/autoports/qwen_qwen4_35b_a3b/reference/data \
    && mv $SNAP.tmp $SNAP; fi
  export PYTHONPATH=$SNAP:$PYTHONPATH; cd $SNAP; echo "[devjob] snapshot $SNAP" >&2
fi
START=$(date -u +%FT%TZ); COMMIT=$(git -C $REPO rev-parse --short HEAD)
echo "[devjob] start $NAME $START log=$LOG" >&2
export TT_METAL_TRACE_ALLOC_TRACKING=${TT_METAL_TRACE_ALLOC_TRACKING:-1}
# every descendant inherits DEVJOB_TAG, also those that setsid into their own session (vllm serve in serve_run.sh)
export DEVJOB_TAG=$$-$NAME
killjob() { for d in /proc/[0-9]*; do grep -qzx "DEVJOB_TAG=$DEVJOB_TAG" $d/environ 2>/dev/null && kill -$1 ${d#/proc/} 2>/dev/null; done; }
setsid timeout -s INT --kill-after=60 $TO "$@" > >(tee $LOG) 2>&1 &
PID=$!
# watchdog
( last=$(date +%s); prev=0
  while kill -0 $PID 2>/dev/null; do sleep 30
    sz=$(stat -c %s $LOG 2>/dev/null || echo 0)
    if [ "$sz" != "$prev" ]; then prev=$sz; last=$(date +%s); fi
    if [ $(( $(date +%s) - last )) -gt $HANG_S ]; then echo "[devjob] HANG: no output for ${HANG_S}s, killing" >> $LOG
      pkill -INT -s $PID 2>/dev/null; killjob INT; sleep 20; pkill -KILL -s $PID 2>/dev/null; killjob KILL; break; fi
  done ) &
WD=$!
wait $PID; RC=$?
kill $WD 2>/dev/null
END=$(date -u +%FT%TZ)
UNCLEAN=0
[ $RC -ge 124 ] && UNCLEAN=1
grep -q -E "TT_THROW|TT_FATAL|HANG: no output|potential hang detected|DEVJOB_UNCLEAN" $LOG && UNCLEAN=1
# leftover holders started by this job's session
sleep 2
if [ $UNCLEAN = 1 ]; then
  echo "[devjob] unclean exit rc=$RC: resetting boards" >&2
  pkill -KILL -s $PID 2>/dev/null; killjob KILL; sleep 3
  tt-smi -r >> $LOG 2>&1; sleep 60
fi
# commits made by other agents while this job ran may have stashed files it read: flag them (rerun if results look odd)
NCOMMITS=$(git -C $REPO rev-list --count --since="$START" HEAD 2>/dev/null || echo 0)
TREE=""; [ "$NCOMMITS" != "0" ] && TREE=" tree_changed=$NCOMMITS"
echo "$NAME start=$START end=$END rc=$RC unclean=$UNCLEAN commit=$COMMIT log=$LOG$TREE locked=$LOCKED repo=$(basename $REPO)" >> $JL
echo "[devjob] end $NAME rc=$RC unclean=$UNCLEAN" >&2
exit $RC
