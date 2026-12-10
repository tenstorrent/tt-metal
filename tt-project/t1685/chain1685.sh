#!/bin/bash
# chain1685.sh <name> <full|warm>
# Task 1685: at most TWO named jobs on blx04's broker (600 s each, preemptable), each `run1685.sh 570 <blocks>` with
# the plan mos-n243-f6-t-s44 in every block. From tt-project/t1496/chain1496.sh, with a second job from here.
#   job 1   full: ph1m ph1u ph1p (6 forwards each)      warm: phwm phwu phwp (each clip stops after forward 1)
#   job 2   ph2m ph2u ph2p, submitted only if job 1's m and u blocks both passed; ph2q takes the place of ph2p when
#           job 1's p block started and did not pass. If job 1's m or u block did not pass, the chain stops with a
#           note and submits nothing more.
# A block's result is read from run1685.sh's markers /home/smarton/fasth3/data/t1685/out/<label>/block.<job>.rc
# (0 = passed) and block.<job>.started. The cap of 2 device jobs counts the ids in every chain's .ran file of this
# folder. The submits go through this folder's blx04-submit.sh and chain_job, so a rerun after a reboot adopts the
# recorded jobs instead of submitting them again.
# Launch: ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1685/chain1685.sh <name> <full|warm>
# Writes <name>.done with the last job's exit code (75 when the driver was ended from outside), <name>.log, <name>.state.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; Q=/home/smarton/fasth3/data/t1685
N=${1:?name}; MODE=${2:?full or warm}; PLAN=mos-n243-f6-t-s44
case $MODE in full) J=1 ;; warm) J=w ;; *) echo "$N: the mode is full or warm"; exit 2 ;; esac
CAP=2   # task 1685: at most 2 device jobs in total
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=2
FAIL=0; ENDED=0; trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $rc != 0 ] || [ $ENDED = 1 ] || rc=75; echo $rc > "$M"' EXIT
now() { TZ=America/Toronto date '+%H:%M EST'; }
note() { ttp note "LINE: task #1685 $N: $*" >> $D/$N.log 2>&1 || true; }
ran_all() { cat $D/*.ran 2>/dev/null | sort -u | grep -c . || true; }
recorded() { awk -F'\t' -v k="$1" '$1 == k { s = $2 } END { exit !(s == "job" || s == "end") }' "$CHAIN_STATE" 2>/dev/null; }
mark() {  # mark <label> <job id> <rc|started>: the marker's text, empty when the block left none in that job
  local f j
  case $2 in ''|*[!0-9]*) return 0 ;; esac
  for f in $Q/out/$1/block.*.$3; do
    [ -e "$f" ] || continue
    j=${f##*/block.}; j=${j%.$3}
    case $j in ''|*[!0-9]*) continue ;; esac
    if [ "$((10#$j))" = "$((10#$2))" ]; then cat "$f"; return 0; fi
  done
  return 0
}
submit() {  # the submit script, and a note the moment the broker has the job
  local out rc=0 id why
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  if [ -n "$id" ]; then
    : > $D/$N.refused; echo "$id" >> $D/$N.ran
    note "blx04 job $id (blocks $BLOCKS) submitted $(now), 600 s preemptable"
  else
    why=$(printf '%s\n' "$out" | tail -1 | cut -c1-200)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      echo "$why" > $D/$N.refused
      note "the blx04 submit waits (rc $rc): $why; it retries every 60 s $(now)"
    fi
  fi
  return $rc
}
job() {  # job <k>: submit job k with $BLOCKS (or adopt the recorded one) and wait for it; sets JID, JEXIT
  local k=$1 spec=$D/$N.$1.spec rc=0
  recorded $N.$k || [ "$(ran_all)" -lt $CAP ] || { echo "$N: the task's cap of $CAP jobs is used" >> $D/$N.log; FAIL=9; exit 9; }
  printf 'ID=flash-t1685-%s-%s\nTASK=t1685\nCONFIG=flash-t1685-%s-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1685.sh 570 %s\n' \
    "$N" "$k" "$N" "$k" "$D" "$P/t636/env636.yaml" "$D" "$BLOCKS" > $spec
  chain_job $N.$k submit $spec || rc=$?
  echo "$N: job $k: id ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-?} exit ${CHAIN_JOB_EXIT:-?} (chain_job rc $rc) $(now)" >> $D/$N.log
  JID=${CHAIN_JOB_ID:-}; JEXIT=${CHAIN_JOB_EXIT:-$rc}; case $JEXIT in ''|*[!0-9]*) JEXIT=1 ;; esac
  [ $rc = 0 ] || [ "$JEXIT" != 0 ] || JEXIT=1
  [ -n "$JID" ] || { note "job $k got no broker id (chain_job rc $rc) $(now): the chain stops"; FAIL=$JEXIT; exit $JEXIT; }
}

# The unmarked block goes first in job 1: it pays the whole cold kernel compile with stock SDPA kernels, so a
# marked block that hangs still leaves every other kernel and the unmarked arm warm for the last job.
BLOCKS="ph${J}u=$PLAN ph${J}m=$PLAN ph${J}p=$PLAN"
job 1
m=$(mark ph${J}m $JID rc); u=$(mark ph${J}u $JID rc); p=$(mark ph${J}p $JID rc); ps=$(mark ph${J}p $JID started)
pt=${p:-not run}; if [ -z "$p" ] && [ -n "$ps" ]; then pt="started and cut"; fi
res="job $JID ended $(now) (exit $JEXIT): marked ${m:-not run}, unmarked ${u:-not run}, pack 64 $pt (block exit codes, 0 = passed)"
if [ "$m" != 0 ] || [ "$u" != 0 ]; then
  note "$res; the marked or the unmarked block did not pass: the chain stops, nothing more is submitted"
  [ "$JEXIT" != 0 ] || JEXIT=6
  FAIL=$JEXIT; exit $JEXIT
fi
A=p; if [ -n "$ps" ] && [ "$p" != 0 ]; then A=q; fi
BLOCKS="ph2m=$PLAN ph2u=$PLAN ph2$A=$PLAN"
note "$res; job 2 follows with $BLOCKS"
job 2
m=$(mark ph2m $JID rc); u=$(mark ph2u $JID rc); p=$(mark ph2$A $JID rc)
note "job $JID ended $(now) (exit $JEXIT): marked ${m:-not run}, unmarked ${u:-not run}, pack arm ph2$A ${p:-not run} (block exit codes, 0 = passed)"
FAIL=$JEXIT
ENDED=1
exit $FAIL
