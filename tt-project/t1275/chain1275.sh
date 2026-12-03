#!/bin/bash
# chain1275.sh: task #1275's jobs on blx04's broker, one after another: 3 started jobs and 30 box-minutes at most.
#  A  run1275.sh <ltx-rt> lxa 570 s6-d,hp-d  arm S (video shift 6.0 on the request) and arm H (896x512 x 158), one load
#     rowsA1275.sh (CPU)                     job A's level rows into NOTES.md, before job B is submitted
#  B  run1275.sh <ltx-rt> twin 570 fp-d      ltx-rt set like main: job 514's request, start noise and kwargs
#  C  runc1275.sh <main> 570                 tt-metal main at its own default load line; only when A and B kept all
#                                            three clips and a job and 600 s of box time are left
# A or B is submitted a second time only when its job was cut (exit 7, preempted) with a clip missing; a job that
# failed is not repeated: the chain stops before C and the wake reads the log. A job cancelled or expired in the
# queue never started and is no try; nor is one the broker dropped before our script printed a line (3 at most).
# A relaunch replays the state file: no job is submitted twice.
# Launch: ttp detach chain1275 --idle-ok "waits on the blx04 broker" -- bash chain1275.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1275; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain1275; CAP=3; BOX=1800
LTX=51a4e808fa4cca47283d69986316456cc35e3467; MAINSHA=ef845e9eb28a370e7f7c19f3cba6dd46803dddc5
export FH_URGENT_TASK=t1275
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=3
FAIL=0; nostart=0; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
ran_all() { sort -u $D/$N.ran 2>/dev/null | grep -c . || true; }
known() { cut -f1 $CHAIN_STATE 2>/dev/null | grep -qxF "$1"; }
used() {  # box seconds of the started jobs: each job's line of boxtime.txt (our script's run time), else 600
  local id s n=0
  for id in $(sort -u $D/$N.ran 2>/dev/null); do
    s=$(awk -v id="$id" '$1 == id { v = $3 } END { print v }' $R/out/boxtime.txt 2>/dev/null)
    case $s in '' | *[!0-9]*) s=600 ;; esac
    n=$((n + s))
  done
  echo $n
}
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
place() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { print $1; f = 1; exit } END { if (!f) print "0 (running or ended)" }'; }
ahead() {  # FastH3 jobs running or in line before ours
  tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^RUNNING/ { s = 1; next } /^QUEUED/ { s = 2; next } /^RECENT/ { s = 0 }
    s == 2 && $2 == id { exit } s && /fasth3\/tt-metal\/tt-project\/t[0-9]+\// { n++ } END { print n + 0 }'; }
submit() {  # the submit script, and the LINE note the moment the broker has the job
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "LINE: task #1275 $STEP blx04 job $id, position $(place "$id"), our jobs ahead $(ahead "$id") ($(now), 600 s preemptable)" >> $D/$N.log 2>&1 || true
  return $rc
}
one() {  # one <step> <command after 'bash '> <its input check>: one job that starts. 0 = a job started and ended
  local key spec=$D/spec-$1.txt t=0 rc hold n why s
  STEP=$1; L=; CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=
  printf 'ID=t1275-%s\nTASK=t1275\nCONFIG=t1275-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s\n' \
    $1 $1 $R $P/t636/env636.yaml "$2" > $spec.tmp && mv $spec.tmp $spec
  while [ $t -lt 30 ]; do  # a cancel or an expiry in the queue is no try
    key=$1; [ $t = 0 ] || key=$1.r$t; t=$((t + 1))
    if ! known $key; then
      [ "$(ran_all)" -lt $CAP ] || { say "$key: job cap $CAP of the task reached: nothing submitted"; return 1; }
      [ $(($(used) + 600)) -le $BOX ] || { say "$key: $(used) box seconds used, no 600 left inside $BOX: nothing submitted"; return 1; }
      bash $3 >> $D/$N.log 2>&1 || { say "$key input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; return 1; }
    fi
    rc=0; chain_job $key submit $spec < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id); n=0
      say "$key job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$key job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    if [ "$CHAIN_JOB_EXIT" != 0 ] && [ -n "$CHAIN_JOB_ID" ] && [ $nostart -lt 3 ] && ! { [ -n "$L" ] && grep -aqE "(^|\\] )T1275|$FAULTS" "$L"; }; then
      nostart=$((nostart + 1))
      say "$key job=$CHAIN_JOB_ID ended ${CHAIN_JOB_STATUS:-unknown} before our script ran (dropped from the line; no try, $nostart of 3)"
      sleep 120; continue
    fi
    [ -n "$CHAIN_JOB_ID" ] || { say "$key: no job id (rc=$rc): chain stops"; FAIL=12; return 1; }
    grep -qx "$CHAIN_JOB_ID" $D/$N.ran 2>/dev/null || echo "$CHAIN_JOB_ID" >> $D/$N.ran
    sleep $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 20)
    if [ -n "$L" ] && grep -aqE "$FAULTS" "$L"; then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$(grep -aE "$FAULTS" "$L" | head -3)" > $D/$N.safety_stop
      say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"; FAIL=99; exit 0
    fi
    why=; for s in $R/out/*/stopped; do [ ! -s "$s" ] || why="$why ($(head -c 300 "$s" | tr '\n' ' '))"; done
    say "$key job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: clips kept: $(ls $R/out/*/*.yuv 2>/dev/null | xargs -r -n1 basename | tr '\n' ' ')$why; box seconds so far $(used)"
    ttp note "task #1275 $key: blx04 job $CHAIN_JOB_ID ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS)$why" >> $D/$N.log 2>&1 || true
    return 0
  done
  say "$1: no job started in $t submits"; FAIL=12; return 1
}
cut_short() { [ "$CHAIN_JOB_EXIT" = 7 ] || [ "$CHAIN_JOB_STATUS" = preempted ]; }
clip() { [ -s $R/out/$1.json ] && [ "$(stat -c %s $R/out/$1.yuv 2>/dev/null)" = "$2" ]; }
haveS() { clip lxa/lxa-s6-d-s44 244629504; }
haveH() { clip lxa/lxa-hp-d-s44 108724224; }
haveT() { clip twin/twin-fp-d-s44 244629504; }
finish() { say "chain done fail=$FAIL: $*"; [ ! -x $D/post1275.sh ] || $P/harness/bin/fasth3-cpu bash $D/post1275.sh >> $D/$N.log 2>&1 || say "post1275.sh failed (see $N.log)"; exit 0; }

A="$D/run1275.sh $LTX lxa 570 s6-d,hp-d"; AC="$D/run1275.sh $LTX lxa check s6-d,hp-d"
B="$D/run1275.sh $LTX twin 570 fp-d"; BC="$D/run1275.sh $LTX twin check fp-d"
C="$D/runc1275.sh $MAINSHA 570"; CC="$D/runc1275.sh $MAINSHA check"

one A1 "$A" "$AC" || finish "job A did not start"
if ! { haveS && haveH; }; then
  if cut_short; then one A2 "$A" "$AC" || true; else FAIL=1; fi
fi
grep -q '^## Job A rows' $D/NOTES.md || $P/harness/bin/fasth3-cpu bash $D/rowsA1275.sh >> $D/$N.log 2>&1 || say "rowsA1275.sh failed (see $N.log)"
haveS || haveH || { FAIL=2; finish "job A kept no clip: B and C not submitted"; }
grep -q '^## Job A rows' $D/NOTES.md || { FAIL=3; finish "job A's rows are not in the notes: B not submitted"; }

one B1 "$B" "$BC" || finish "job B did not start"
if ! haveT; then
  if cut_short; then one B2 "$B" "$BC" || true; else FAIL=1; fi
fi

if haveS && haveH && haveT; then
  if one C1 "$C" "$CC"; then
    [ "$CHAIN_JOB_EXIT" = 0 ] || say "job C ended with exit $CHAIN_JOB_EXIT: one try only, no resume"
  else
    say "main at its default: not run (no job or no 600 s of box time left)"
  fi
else
  [ $FAIL != 0 ] || FAIL=4
  say "main at its default: not submitted by the chain (a clip of A or B is missing: S $(haveS && echo kept || echo missing), H $(haveH && echo kept || echo missing), twin $(haveT && echo kept || echo missing)); the wake decides what the last job is"
fi
finish "jobs started $(ran_all), box seconds $(used)"
