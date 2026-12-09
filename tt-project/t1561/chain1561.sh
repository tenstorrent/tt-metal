#!/bin/bash
# chain1561.sh (no arguments): the device test on the head to be pushed, after that head's build ends
# Task 1561's copy of task 1540's chain1540h.sh: names and paths changed, and one arm added in front (optest).
# Head dda3df31bb44 (origin/ltx-rt ba296b215de6 + the extra-cores commit, its op test on the Galaxy's whole mesh), its tree
# copy and build 31b1be538848 (equal build inputs). Labels are new (optestb, headf, headh, flashonheadb_15) so that nothing
# of head b4574fcadc8b's jobs (340, 348, 352) is adopted or kept. Arm headf: the Flash 10 s first + last clip as served.
# Arm headh: the 8-step HyperFlow text clip with H3_VAE_DECODER_MM_FIDELITY=off (the decoder as before ltx-rt
# ba296b215de6, which changed text jobs' decode), to be byte-equal to the old base's bytes: the denoise is what this
# commit could touch, and the first + last decode did not change.
# It submits nothing before harness/bin/fasth3-blx04-turn exists (coordinator's update of 12-09 00:13 EST).
# Arm optest first: the op test of the extra worker cores (optest1561.sh), one job.
# Then arm head10 (the UNCHANGED check): a Flash 10 s first + last clip and the served 8-step HyperFlow clip, to be
# byte-equal to the base's (task 1510's head10l and servedbase rows). Then arm flashonhead_15: the Flash 15 s first +
# last clip of seed 44 on the head's default (Q 256 / K 512 on 112 cores), to be byte-equal to arm flashon112_15's.
# blx04 jobs of 600 s, preemptable, one after the other; a job cut by its clock (exit 7) is followed by the next one,
# up to 3 an arm. A device fault in a job's broker log stops the chain. A rerun submits nothing twice.
# It ends by writing /home/smarton/fasth3/data/t1561/HEADCHECK.txt, whose last line is `CHAIN1561 DONE`.
#   from /home/smarton/fasth3/tt-metal/tt-project/worktrees/t1561:
#   ttp detach chain1561 --idle-ok "waits on the tree build, then the blx04 broker" -- bash tt-project/t1561/chain1561.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1561; P=/home/smarton/fasth3/tt-metal/tt-project
# device-lint's last-resort rule (correction #4346) wants the reason a job goes to blx04:
export FASTH3_BLX04_REASON="exabox has no free node tonight and nothing of task 1561 moves there (coordinator's update of 2026-12-09 00:13 EST); blx04 is FastH3's dev box"
N=chain1561; MAXJOBS=3; ARMS="optestb headf headh flashonheadb_15"
SHA=$(cat /home/smarton/fasth3/data/t1561/tree-dda3df31bb44/COMMIT 2>/dev/null)
[ -n "$SHA" ] || { echo "$N: no tree copy at /home/smarton/fasth3/data/t1561/tree-dda3df31bb44"; exit 3; }
FP15=wex4s-n362-f6-e-s44,ex4s-n362-f6-e-s44
FP10=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44
FPH=whmos-n124-f8-t-s44,hmos-n124-f8-t-s44
# One driver: a second call finds the first, waits for it to end and keeps its result: never two on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1561.sh"; then
  echo "$N: driver $other already runs; waiting for it $(TZ=America/Toronto date '+%H:%M EST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1561.sh"; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
rm -f $R/HEADCHECK.txt
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=2
FAIL=0; STOP=0
# A driver ended from outside (a reboot, a kill) before its last line leaves 75, never a clean 0.
ENDED=0; trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $rc != 0 ] || [ $ENDED = 1 ] || rc=75; echo $rc > "$M"' EXIT
now() { TZ=America/Toronto date '+%H:%M EST'; }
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
  local k=0 spec=$D/spec-$LABEL.txt rc ev plan=$FP15 cmd chk
  case $LABEL in headf*) plan=$FP10 ;; headh*) plan=$FPH ;; esac
  cmd="bash $D/run1561.sh $SHA $LABEL 570 $plan -"; chk="bash $D/run1561.sh $SHA $LABEL check $plan -"
  case $LABEL in optest*) cmd="bash $D/optest1561.sh $SHA 570"; chk="bash $D/optest1561.sh $SHA check" ;; esac
  printf 'ID=flash-t1561-%s\nTASK=t1561\nCONFIG=flash-t1561-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=%s\n' \
    $LABEL $LABEL $R $P/t636/env636.yaml "$cmd" > $spec.tmp && mv $spec.tmp $spec
  while [ $k -lt $MAXJOBS ]; do
    k=$((k + 1))
    $chk >> $D/$N.log 2>&1 || { say "$LABEL.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; AFAIL=13; return 0; }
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
flock /home/smarton/fasth3/data/builds/31b1be538848.lock true; say "build lock free"
# blx04's turn rule: one FastH3 job in the broker at a time, another owner's waiting job first. device-lint answers 75
# for it once this file exists (chainlib retries each minute); before that nothing is submitted.
while [ ! -x $P/harness/bin/fasth3-blx04-turn ]; do sleep 60; done; say "turn check present"
for a in $ARMS; do
  [ $STOP = 0 ] || { SUMMARY="$SUMMARY $a=not-run"; continue; }
  arm $a
  SUMMARY="$SUMMARY $a=$AFAIL"; [ $AFAIL = 0 ] || FAIL=$AFAIL
done
T=$R/HEADCHECK.txt.tmp
{ echo "Head check 1561: head $SHA on its own build $(cat $R/tree-dda3df31bb44/BUILD)"
  echo "want (first 16 of frames_sha256): Flash 10 s first + last s44 0b9816e082610250 and HyperFlow 8-step s44 e3cfdbb1a5528bec"
  echo "base: ltx-rt ba296b215de6. HyperFlow (arm headh) is rendered with H3_VAE_DECODER_MM_FIDELITY=off, the decoder as before"
  echo "ba296b215de6, against the bytes of the old base 891bd27dc747; the Flash clips run as served (first + last decode unchanged)"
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
  echo "op test: $(grep -E '^=+ .*(passed|failed|error)' $R/out/optest/run.last.log 2>/dev/null | tail -1)"
  echo "chain events:"; sed 's/^/  /' $D/$N.results 2>/dev/null
  echo "arms (0 = the plan is kept):$SUMMARY; chain fail=$FAIL $(now)";
  if [ "$FAIL" = 0 ] && [ "$STOP" = 0 ] && grep -q '^HEADCHECK PASS' $T; then echo "LAND CHECK PASS"; else echo "LAND CHECK FAIL"; fi
  echo "CHAIN1561 DONE"; } > $T
mv $T $R/HEADCHECK.txt
ENDED=1
say "chain done fail=$FAIL:$SUMMARY"  # the driver ends 0 once HEADCHECK.txt is written; chain1561.done holds fail
