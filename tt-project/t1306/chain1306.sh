#!/bin/bash
# chain1306.sh: task #1306's blx04 broker jobs (one; a second only when the first did not keep every block of
# forward 1). chain1305.sh's pattern. Each job is 600 s, preemptable, first in, first out in the broker's line:
# nothing here jumps, pulls or cancels another tenant's job. At most CAP jobs that ran.
#  A1: run1306.sh <ltx-rt commit> pin 570 cpu-both    (job 643's tree and settings, arm cpu-both, forward 1's saves)
#  A2: run1306.sh <ltx-rt commit> pin2 570 cpu-both   only if A1 ran, blocks are missing and no device fault is left:
#      the same render again in its own output folder, keeping the blocks the first job left out.
# Launch: ttp detach chain1306 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1306/chain1306.sh
# Done marker: chain1306.done (its content: 0 ok, 1 saves missing, 5 job did not start, 12/13 submit or input, 99 device fault).
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1306; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain1306; CAP=2
LTX=51a4e808fa4cca47283d69986316456cc35e3467
YUV=244629504  # 158 frames x 1344 x 1152 x 1.5 bytes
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
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
ahead() {  # jobs ahead of ours in the broker's line (the running one counts)
  tt-device-mcp status 2>/dev/null | awk -v id="$1" '
    /^RUNNING/ { s = "r"; next } /^QUEUED/ { s = "q"; next } /^RECENT/ { s = ""; next }
    s == "r" && $1 ~ /^[0-9]+$/ { if ($1 == id) { print 0; f = 1; exit } run = 1 }
    s == "q" && $2 == id { print $1 - 1 + run; f = 1; exit }
    END { if (!f) print "0 (running or ended)" }'
}
submit() {
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out" | tail -n 6
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "LINE: job $id submitted $(now), $(ahead "$id") ahead (task #1306 step $STEP on blx04, 600 s preemptable: $WHAT)" >> $D/$N.log 2>&1 || true
  return $rc
}
one() {  # one <step> <command after 'bash '> <its input check> <what it renders>
  local key spec=$D/spec-$1.txt t=0 rc hold n why s
  STEP=$1; WHAT=$4; L=; CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=
  printf 'ID=t1306-%s\nTASK=t1306\nCONFIG=t1306-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s\n' $1 $1 $R $P/t636/env636.yaml "$2" > $spec.tmp && mv $spec.tmp $spec
  while [ $t -lt 30 ]; do
    key=$1; [ $t = 0 ] || key=$1.r$t; t=$((t + 1))
    if ! known $key; then
      [ "$(ran_all)" -lt $CAP ] || { say "$key: job cap $CAP of the task reached: nothing submitted"; return 1; }
      bash $3 >> $D/$N.log 2>&1 || { say "$key input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; return 1; }
    fi
    rc=0; chain_job $key submit $spec < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id); n=0; say "$key job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$key job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    if [ "$CHAIN_JOB_EXIT" != 0 ] && [ -n "$CHAIN_JOB_ID" ] && [ $nostart -lt 3 ] && ! { [ -n "$L" ] && grep -aqE "(^|\\] )T1306|$FAULTS" "$L"; }; then
      nostart=$((nostart + 1)); say "$key job=$CHAIN_JOB_ID ended status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT before our script ran (dropped from the line; no try, $nostart of 3)"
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
    ttp note "task #1306 step $key: blx04 job $CHAIN_JOB_ID ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS)$why; clips kept: $(ls $R/out/*/*.yuv 2>/dev/null | xargs -r -n1 basename | tr '\n' ' '); forward 1 blocks on disk $(ls $R/blocks/dev/B[0-9][0-9].npy 2>/dev/null | grep -c .) of 50" >> $D/$N.log 2>&1 || true
    return 0
  done
  say "$1: no job started in $t submits"; FAIL=12; return 1
}
clip() { [ -s $R/out/$1.json ] && [ "$(stat -c %s $R/out/$1.yuv 2>/dev/null)" = "$YUV" ]; }
BL=$R/blocks/dev
nblocks() { ls $BL/B[0-9][0-9].npy 2>/dev/null | grep -c . || true; }
have() { clip pin/pin-cpu-both-s44 && [ -s $BL/E.npy ] && [ "$(nblocks)" = 50 ]; }
finish() {
  say "chain done fail=$FAIL: $*; blocks on disk $(nblocks) of 50"
  [ ! -x $D/post1306.sh ] || $P/harness/bin/fasth3-cpu bash $D/post1306.sh >> $D/$N.log 2>&1 || say "post1306.sh failed (see $N.log)"
  exit 0
}
A="$D/run1306.sh $LTX pin 570 cpu-both"; AC="$D/run1306.sh $LTX pin check cpu-both"
B="$D/run1306.sh $LTX pin2 570 cpu-both"; BC="$D/run1306.sh $LTX pin2 check cpu-both"
WHATA="LightX2V reference clip ex4, seed 44, 158 frames, arm cpu-both, with forward 1's block outputs read to the host"
if one A1 "$A" "$AC" "$WHATA"; then
  [ ! -e $D/$N.safety_stop ] || finish "stopped after a device fault"
  if ! have; then
    if clip pin/pin-cpu-both-s44; then
      if one A2 "$B" "$BC" "$WHATA: the blocks the first job left out"; then :; else say "job A2 did not start"; fi
    else
      if one A2 "$A" "$AC" "$WHATA: the first job kept no clip"; then :; else say "job A2 did not start"; fi
    fi
  fi
else
  say "job A1 did not start"; [ $FAIL != 0 ] || FAIL=5
fi
[ ! -e $D/$N.safety_stop ] || finish "stopped after a device fault"
have || { [ $FAIL != 0 ] || FAIL=1; say "saves missing: E $([ -s $BL/E.npy ] && echo yes || echo no), blocks $(nblocks) of 50, clip $(clip pin/pin-cpu-both-s44 && echo kept || echo missing)"; }
finish "jobs started $(ran_all)"
