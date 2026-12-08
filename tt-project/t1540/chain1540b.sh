#!/bin/bash
# chain1540b.sh (no arguments): the stop-check A/B of the 112-core even split, after the tree's build ends
# Flash 15 s first + last (1344x768, 362 frames, 6 forwards) at 14208 rows a device, same plan and seeds as task
# 1510's arms: flashx0_15 (MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0: Q 192 / K 512 on 110 cores) then flashon112_15
# (the tree's default: Q 256 / K 512 on 112 cores), on commit 16490d010193's tree copy and its own keyed build.
# blx04 jobs of 600 s, preemptable, one after the other. Timing only: nothing is scored, posted or handed off here.
# A job ended by a preempt, a kill or its own clock (exit 7) is followed by the next one, up to 3 an arm; any other
# failure stops the arm.
# A device fault in a job's broker log stops the chain. A rerun with the same state file submits nothing twice.
# It ends by writing /home/smarton/fasth3/data/t1540/AB112.txt, whose last line is `CHAIN1540B DONE`.
#   from /home/smarton/fasth3/tt-metal/tt-project/worktrees/t1540:
#   ttp detach chain1540b --idle-ok "waits on the tree build, then the blx04 broker" -- bash tt-project/t1540/chain1540b.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1540; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain1540b; MAXJOBS=3; ARMS="flashx0_15 flashon112_15"
SHA=$(cat /home/smarton/fasth3/data/t1540/tree-16490d010193/COMMIT 2>/dev/null)
[ -n "$SHA" ] || { echo "$N: no tree copy at /home/smarton/fasth3/data/t1540/tree-16490d010193"; exit 3; }
FP15=wex4s-n362-f6-e-s44,ex4s-n362-f6-e-s44,ex4s-n362-f6-e-s42,ex4s-n362-f6-e-s43
# One driver: a second call finds the first, waits for it to end and keeps its result: never two on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1540b.sh"; then
  echo "$N: driver $other already runs; waiting for it $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1540b.sh"; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
rm -f $R/AB112.txt
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=2
FAIL=0; STOP=0
# A driver ended from outside (a reboot, a kill) before its last line leaves 75, never a clean 0.
ENDED=0; trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $rc != 0 ] || [ $ENDED = 1 ] || rc=75; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
state() { echo "$(ls $R/out/$LABEL/*.json 2>/dev/null | grep -c . || true) clips kept under $LABEL"; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}

# arm <label>: at most MAXJOBS jobs of one arm. Sets AFAIL (0: the plan is kept).
arm() {
  LABEL=$1; AFAIL=0
  local k=0 spec=$D/spec-$LABEL.txt rc ev
  printf 'ID=flash-t1540-%s\nTASK=t1540\nCONFIG=flash-t1540-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1540.sh %s %s 570 %s -\n' \
    $LABEL $LABEL $R $P/t636/env636.yaml $D $SHA $LABEL "$FP15" > $spec.tmp && mv $spec.tmp $spec
  while [ $k -lt $MAXJOBS ]; do
    k=$((k + 1))
    bash $D/run1540.sh $SHA $LABEL check "$FP15" - >> $D/$N.log 2>&1 || { say "$LABEL.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; AFAIL=13; return 0; }
    rc=0; chain_job $LABEL.$k $D/blx04-submit.sh $spec < /dev/null || rc=$?
    say "$LABEL.$k job=${CHAIN_JOB_ID:-none} status=${CHAIN_JOB_STATUS:-none} exit=${CHAIN_JOB_EXIT:-none} rc=$rc: $(state)"
    # no job (every submit refused, or an earlier driver died inside its submit) or the broker out of reach: the
    # next arm would meet the same, so the chain stops
    case "$rc:${CHAIN_JOB_ID:-none}" in 11:*|14:*|255:*|*:none) say "$LABEL.$k: no job or no answer (rc=$rc): chain stops"; AFAIL=12; STOP=1; return 0 ;; esac
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      say "device fault after our job $CHAIN_JOB_ID: chain stopped, no retry"
      AFAIL=99; STOP=1; return 0
    fi
    [ "$CHAIN_JOB_EXIT" != 0 ] || { AFAIL=0; return 0; }
    AFAIL=1; case $CHAIN_JOB_EXIT in ''|*[!0-9]*) ;; *) AFAIL=$CHAIN_JOB_EXIT ;; esac
    # exit 7: the job's clock ran out with clips left (a cold kernel cache on a new build): the next job resumes
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ]; then
      [ $k -lt $MAXJOBS ] || { say "job $CHAIN_JOB_ID ended by a preempt or a kill again: arm $LABEL stops"; return 0; }
      say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): retried once"
      sleep 120; continue  # users go first: the next job waits its turn
    fi
    say "job $CHAIN_JOB_ID ended $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): arm $LABEL stops, no retry"; return 0
  done
}

SUMMARY=
# The tree's keyed build may still run (fasth3-build --tree holds this lock for its whole run): wait for its end.
flock /home/smarton/fasth3/data/builds/16490d010193.lock true; say "build lock free"
for a in $ARMS; do
  [ $STOP = 0 ] || { SUMMARY="$SUMMARY $a=not-run"; continue; }
  arm $a
  SUMMARY="$SUMMARY $a=$AFAIL"; [ $AFAIL = 0 ] || FAIL=$AFAIL
done
T=$R/AB112.txt.tmp
{ echo "A/B 1540: Flash 15 s first + last at 14208 rows a device: flashx0_15 = MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0"
  echo "(Q 192 / K 512 on 110 cores), flashon112_15 = the tree's default (Q 256 / K 512 on 112 cores, 7 chunks each);"
  echo "tree $SHA on its own build $(cat $R/tree-16490d010193/BUILD); plan $FP15; timing only"
  echo "task 1510 on its tree and task 1442's build (mean call s; later forwards s each): flashq192_15 28.826; 4.358, flashq256_15 29.088; 4.416"
  python3 $D/probe1540.py $R $CHAIN_STATE $ARMS 2>&1
  echo "chain events:"; sed 's/^/  /' $D/$N.results 2>/dev/null
  echo "arms (0 = the plan is kept):$SUMMARY; chain fail=$FAIL $(now)"; echo "CHAIN1540B DONE"; } > $T
mv $T $R/AB112.txt
ENDED=1
say "chain done fail=$FAIL:$SUMMARY"  # the driver ends 0 once AB112.txt is written; chain1540b.done holds fail
