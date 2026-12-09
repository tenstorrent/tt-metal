#!/bin/bash
# chain1540h.sh (no arguments): the device test on the head to be pushed, after that head's build ends
# Head 141f1387e2f1 (origin/ltx-rt 891bd27dc747 + the extra-cores commit), its tree copy and its own keyed build.
# Arm head10 first (the UNCHANGED check): a Flash 10 s first + last clip and the served 8-step HyperFlow clip, to be
# byte-equal to the base's (task 1510's head10l and servedbase rows). Then arm flashonhead_15: the Flash 15 s first +
# last clip of seed 44 on the head's default (Q 256 / K 512 on 112 cores), to be byte-equal to arm flashon112_15's.
# blx04 jobs of 600 s, preemptable, one after the other; a job cut by its clock (exit 7) is followed by the next one,
# up to 3 an arm. A device fault in a job's broker log stops the chain. A rerun submits nothing twice.
# It ends by writing /home/smarton/fasth3/data/t1540/HEAD141.txt, whose last line is `CHAIN1540H DONE`.
#   from /home/smarton/fasth3/tt-metal/tt-project/worktrees/t1540:
#   ttp detach chain1540h --idle-ok "waits on the tree build, then the blx04 broker" -- bash tt-project/t1540/chain1540h.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1540; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain1540h; MAXJOBS=3; ARMS="head10 flashonhead_15"
SHA=$(cat /home/smarton/fasth3/data/t1540/tree-141f1387e2f1/COMMIT 2>/dev/null)
[ -n "$SHA" ] || { echo "$N: no tree copy at /home/smarton/fasth3/data/t1540/tree-141f1387e2f1"; exit 3; }
FP15=wex4s-n362-f6-e-s44,ex4s-n362-f6-e-s44
FP10H=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,whmos-n124-f8-t-s44,hmos-n124-f8-t-s44
# One driver: a second call finds the first, waits for it to end and keeps its result: never two on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1540h.sh"; then
  echo "$N: driver $other already runs; waiting for it $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1540h.sh"; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
rm -f $R/HEAD141.txt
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
  local k=0 spec=$D/spec-$LABEL.txt rc ev plan=$FP15
  case $LABEL in head*) plan=$FP10H ;; esac
  printf 'ID=flash-t1540-%s\nTASK=t1540\nCONFIG=flash-t1540-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1540.sh %s %s 570 %s -\n' \
    $LABEL $LABEL $R $P/t636/env636.yaml $D $SHA $LABEL "$plan" > $spec.tmp && mv $spec.tmp $spec
  while [ $k -lt $MAXJOBS ]; do
    k=$((k + 1))
    bash $D/run1540.sh $SHA $LABEL check "$plan" - >> $D/$N.log 2>&1 || { say "$LABEL.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; AFAIL=13; return 0; }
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
# The head's keyed build may still run (fasth3-build --tree holds this lock for its whole run): wait for its end.
flock /home/smarton/fasth3/data/builds/141f1387e2f1.lock true; say "build lock free"
for a in $ARMS; do
  [ $STOP = 0 ] || { SUMMARY="$SUMMARY $a=not-run"; continue; }
  arm $a
  SUMMARY="$SUMMARY $a=$AFAIL"; [ $AFAIL = 0 ] || FAIL=$AFAIL
done
T=$R/HEAD141.txt.tmp
{ echo "Head check 1540: head $SHA on its own build $(cat $R/tree-141f1387e2f1/BUILD)"
  echo "want (first 16 of frames_sha256): Flash 10 s first + last s44 0b9816e082610250 and HyperFlow 8-step s44 e3cfdbb1a5528bec"
  echo "(task 1510's head10l and servedbase rows: the base's bytes); Flash 15 s first + last s44 8adfa694a6742f08 (arm flashon112_15)"
  python3 - $R $ARMS <<'PY' 2>&1
import json, os, sys
want = {"ex4s-n243-f6-e-s44": "0b9816e082610250", "hmos-n124-f8-t-s44": "e3cfdbb1a5528bec", "ex4s-n362-f6-e-s44": "8adfa694a6742f08"}
bad = 0; seen = set()
for arm in sys.argv[2:]:
    f = f"{sys.argv[1]}/out/{arm}/results.jsonl"
    rows = [json.loads(l) for l in open(f)] if os.path.exists(f) else []
    for r in rows:
        if str(r.get("warm_up_clip")) == "True":
            continue
        name = str(r.get("clip", "")).split("-", 1)[-1]; sha = str(r.get("frames_sha256"))[:16]; w = want.get(name)
        ok = "SAME" if sha == w else "DIFFERS"; bad += ok != "SAME"; seen.add(name)
        print(f"{arm} {name} job {r.get('job')} frames {sha} want {w}: {ok}; call {r.get('call_s')} s; sdpa {r.get('sdpa_configs')}")
missing = sorted(set(want) - seen)
print(f"HEADCHECK {'PASS' if not bad and not missing else 'FAIL'}: {bad} differ, missing {missing}")
PY
  echo "chain events:"; sed 's/^/  /' $D/$N.results 2>/dev/null
  echo "arms (0 = the plan is kept):$SUMMARY; chain fail=$FAIL $(now)"; echo "CHAIN1540H DONE"; } > $T
mv $T $R/HEAD141.txt
ENDED=1
say "chain done fail=$FAIL:$SUMMARY"  # the driver ends 0 once HEAD141.txt is written; chain1540h.done holds fail
