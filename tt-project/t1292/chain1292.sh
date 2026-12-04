#!/bin/bash
# chain1292.sh: task #1292's two jobs on blx04's broker, one after the other: 2 started jobs and 20 box-minutes at most.
#  A  run1292.sh <ltx-rt> pin 570 fp-d                 job 562's request (ltx-rt set like main, stage saves) with
#                                                      MINIMAX_H3_AGMM_MODE unset: the tree's default matmul pins
#  B  run1292.sh <ltx-rt> brk 570 bm-d bl-e,ap-e,bm-e  1344x768 x 141 frames at seed 44 on job 561's load line; while time
#                                                      is left, seed 45 at 158, 124 and 141 frames
#     post1292.sh (CPU)                                the stage compare, the level rows, the table and the page
# Not urgent: every submit goes through blx04-submit.sh, which refuses (and is retried a minute later) until gate1290.sh
# is open: task 1290 has its S2: note or is done, and no job of task 1290 is queued or running. Each job is submitted
# once: a job that was cut or failed is not repeated here and the wake reads its log. B does not depend on A. A job
# cancelled or expired in the queue never started and is no try; nor is one the broker dropped before our script printed
# a line (3 at most). A relaunch replays the state file: no job is submitted twice.
# Launch: ttp detach chain1292 --idle-ok "waits on the blx04 broker" -- bash chain1292.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1292; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain1292; CAP=2; BOX=1200  # 1200 = the 20 box-minutes of both jobs together, in seconds; each job's limit is 600 s
LTX=51a4e808fa4cca47283d69986316456cc35e3467
unset FH_URGENT_TASK
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=720; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=2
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
submit() {  # the submit script (gate on task 1290 inside), and the LINE note the moment the broker has the job
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out" | tail -n 6
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "LINE: task #1292 job $STEP: blx04 job $id submitted $(now), place $(place "$id") in line, 600 s preemptable, after the gate on task #1290 opened ($WHAT)" >> $D/$N.log 2>&1 || true
  return $rc
}
one() {  # one <step> <command after 'bash '> <its input check> <what it renders>: one job that starts. 0 = a job started and ended
  local key spec=$D/spec-$1.txt t=0 rc hold n why s
  STEP=$1; WHAT=$4; L=; CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=
  printf 'ID=t1292-%s\nTASK=t1292\nCONFIG=t1292-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s\n' \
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
    if [ "$CHAIN_JOB_EXIT" != 0 ] && [ -n "$CHAIN_JOB_ID" ] && [ $nostart -lt 3 ] && ! { [ -n "$L" ] && grep -aqE "(^|\\] )T1292|$FAULTS" "$L"; }; then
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
    say "$key job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: clips kept: $(ls $R/out/*/*.yuv 2>/dev/null | xargs -r -n1 basename | tr '\n' ' ')$why"
    ttp note "task #1292 job $key: blx04 job $CHAIN_JOB_ID ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS)$why; clips kept: $(ls $R/out/*/*.yuv 2>/dev/null | xargs -r -n1 basename | tr '\n' ' ')" >> $D/$N.log 2>&1 || true
    return 0
  done
  say "$1: no job started in $t submits"; FAIL=12; return 1
}
clip() { [ -s $R/out/$1.json ] && [ "$(stat -c %s $R/out/$1.yuv 2>/dev/null)" = "$2" ]; }
haveP() { clip pin/pin-fp-d-s44 244629504; }   # 158 x 1152 x 1344
haveM() { clip brk/brk-bm-d-s44 218308608; }   # 141 x 1152 x 1344
finish() { say "chain done fail=$FAIL: $*"; [ ! -x $D/post1292.sh ] || $P/harness/bin/fasth3-cpu bash $D/post1292.sh >> $D/$N.log 2>&1 || say "post1292.sh failed (see $N.log)"; exit 0; }

A="$D/run1292.sh $LTX pin 570 fp-d"; AC="$D/run1292.sh $LTX pin check fp-d"
B="$D/run1292.sh $LTX brk 570 bm-d bl-e,ap-e,bm-e"; BC="$D/run1292.sh $LTX brk check bm-d bl-e,ap-e,bm-e"

if one A1 "$A" "$AC" "ltx-rt set like main at its default matmul pins, 1344x768 x 158, seed 44, stage saves"; then
  haveP || { FAIL=1; say "job A: the clip is missing, exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): not repeated by the chain"; }
else
  say "job A did not start"; [ $FAIL != 0 ] || FAIL=5
fi
[ ! -e $D/$N.safety_stop ] || finish "stopped after a device fault"
if one B1 "$B" "$BC" "ltx-rt as it is, 1344x768 x 141 frames at seed 44, then seed 45 at 158, 124 and 141 frames while time is left"; then
  haveM || { [ $FAIL != 0 ] || FAIL=2; say "job B: the 141-frame clip of seed 44 is missing, exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): not repeated by the chain"; }
else
  say "job B did not start"; [ $FAIL != 0 ] || FAIL=6
fi
finish "jobs started $(ran_all); pin $(haveP && echo kept || echo missing), 141 frames at seed 44 $(haveM && echo kept || echo missing)"
