#!/bin/bash
# chain1586.sh
# Task 1586's split jobs on blx04, one at a time, each 600 s and preemptable, at most 5 in all, on the ltx-rt tip
# 632e733c6260 only (coordinator updates 00:13-00:55 EST 12-09). Arms are request keys of drive1586.py (ARMS), each a
# block: warm-up clip, text or first + last seed 42, the hedgehog ex4 flicker clip (seed 44), then one more seed.
#   a  splithf1  HyperFlow 8-step text: as served (S), low-res first stage alone (L)
#   b  splithf2  HyperFlow 8-step text: Sol-Attn alone (A), both on (B, the 12-01 default)
#   c  splitlx   LightX2V first + last, HiFi2 load: as served (S), Sol-Attn 1 dense (A), the tip's preset 2 dense (P)
#   d  splitlf   LightX2V first + last, LoFi ring matmuls at load: LoFi alone (S), LoFi + Sol 1 dense (A, the 12-01
#                default), LoFi + preset (P)
#   e  splitlx2  LightX2V first + last, HiFi2 load: as served (S), low-res first stage alone (L). Added by the update
#                of 01:50 EST 12-09 (the one row no job had); a-d ran 01:10-01:44 EST, so ARMS is e alone, the cap is 5
#                and a refused submit is tried again every 10 minutes (Flash jobs take FastH3's blx04 turns first).
# After each job rows1586.sh <label> (when present) writes the rows and posts them. One job per arm, no second one.
# It ends by writing /home/smarton/fasth3/data/t1586/RESULT.txt, last line `CHAIN1586 DONE`.
#   ttp detach chain1586 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1586/chain1586.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1586; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain1586; MAXJOBS=5; OPT=-
SHA_A=48f9f6a47a132eb8f95c11758282dfad0ab946db; SHA_B=632e733c626087492d717b6d6af0542bfe0d98a1
export FASTH3_BLX04_REASON="one 600 s job for the LightX2V first + last low-res row the 01:50 EST update names; the warm driver of task 1586 runs on blx04 only and no yyz2 lane is READY; one FastH3 job at a time, after the users queued jobs and after Flash jobs (order o639), a refused submit tried again every 10 minutes."
hf() {  # <arm letter>: HyperFlow 8-step text block, the start-picture flicker clip second
  echo "whmos-n243-f8-t-s42-arm$1,hmos-n243-f8-t-s42-arm$1,hex4s-n243-f8-a-s44-arm$1,hmos-n243-f8-t-s43-arm$1"; }
lx() {  # <arm letter>: LightX2V first + last block; the seed 44 clip is the flicker clip
  echo "wlex4s-n243-f4-e-s44-arm$1,lex4s-n243-f4-e-s44-arm$1,lex4s-n243-f4-e-s42-arm$1,lex4s-n243-f4-e-s43-arm$1"; }
ARMS="e"
for f in $R/tree-${SHA_A:0:12}/COMMIT $R/tree-${SHA_B:0:12}/COMMIT $R/jit-a.copied $R/jit-b.copied; do
  [ -e $f ] || { echo "chain1586: $f is missing: run prep1586.sh first"; exit 3; }
done
# One driver: a second call finds the first, waits for it to end and keeps its result: never two on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1586.sh"; then
  echo "$N: driver $other already runs; waiting for it $(TZ=America/Toronto date '+%H:%M EST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1586.sh"; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
rm -f $R/RESULT.txt
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=600; CHAIN_PLAN=6
FAIL=0; WORST=0; nostart=0; STOP=0; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
# A driver ended from outside (a reboot, a kill) before its last line leaves 75, never a clean 0.
ENDED=0; trap 'rc=$?; [ $rc = 0 ] && rc=$WORST; [ $rc != 0 ] || [ $ENDED = 1 ] || rc=75; echo $rc > "$M"' EXIT
now() { TZ=America/Toronto date '+%H:%M EST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
state() { echo "$(ls $R/out/$LABEL/*.json 2>/dev/null | grep -c . || true) clips kept under $LABEL"; }
ran() { sort -u $D/$N.ran 2>/dev/null | grep -c . || true; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE "$FAULTS" "$L"; then grep -aE "$FAULTS" "$L" | head -3; return 0; fi
  return 1
}
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
place() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { print $1; f = 1; exit } END { if (!f) print "0 (running or ended)" }'; }
submit() {  # the submit script, and a note the moment the broker has the job
  local out rc=0 id why
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  if [ -n "$id" ]; then
    : > $D/$N.refused
    ttp note "LINE: task #1586: blx04 job $id ($LABEL on ltx-rt commit ${SHA:0:12}) submitted $(now), place $(place "$id") in line, 600 s preemptable" >> $D/$N.log 2>&1 || true
  else
    # refused or made to wait: the exact reason in a note at once, each new reason once
    why=$(printf '%s\n' "$out" | grep -v '^$' | tail -3 | tr '\n' ' ' | cut -c1-500)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      printf '%s' "$why" > $D/$N.refused
      ttp note "task #1586: submit of the $LABEL job refused or waiting $(now) (rc $rc): $why; the chain retries every 10 minutes" >> $D/$N.log 2>&1 || true
    fi
  fi
  return $rc
}

arm() {  # <arm letter> <jobs left for the later arms>
  local A=$1 later=$2 k=0 spec=$D/spec-$1.txt t started rc L hold n new ev why mine=0
  case $A in
  a) SHA=$SHA_B; LABEL=splithf1; PLAN="$(hf S),$(hf L)" ;;
  b) SHA=$SHA_B; LABEL=splithf2; PLAN="$(hf A),$(hf B)" ;;
  c) SHA=$SHA_B; LABEL=splitlx; PLAN="$(lx S),$(lx A),$(lx P)" ;;
  d) SHA=$SHA_B; LABEL=splitlf; PLAN="$(lx S),$(lx A),$(lx P)" ;;
  e) SHA=$SHA_B; LABEL=splitlx2; PLAN="$(lx S),$(lx L)" ;;
  esac
  FAIL=0
  printf 'ID=h3warm-t1586-%s\nTASK=t1586\nCONFIG=h3warm-t1586-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1586.sh %s %s 570 %s %s\n# blx04 reason: %s\n' \
    $A $LABEL $R $P/t636/env636.yaml $D $SHA $LABEL "$PLAN" "$OPT" "$FASTH3_BLX04_REASON" > $spec.tmp && mv $spec.tmp $spec
  while :; do
    [ $(( $(ran) + later )) -lt "$MAXJOBS" ] || { say "arm $A: no job left (cap $MAXJOBS, $later kept for the later arms): $(state)"; [ $mine -gt 0 ] || FAIL=16; break; }
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
    while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
      t=$((t + 1)); k=$((k + 1))
      bash $D/run1586.sh $SHA $LABEL check "$PLAN" "$OPT" >> $D/$N.log 2>&1 || { say "$A.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; return 0; }
      rc=0; chain_job $A.$k submit $spec < /dev/null || rc=$?
      L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
      if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
        hold=$(running_id); n=0
        say "$A.$k job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
        while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
        continue
      fi
      if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$A.$k job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
      # ended with no line of our run script in its log and no device fault: it never started (dropped from the line).
      # The broker log prefixes each line of ours with "[HH:MM:SS] [stdout] ".
      if [ "$CHAIN_JOB_EXIT" != 0 ] && [ -n "$CHAIN_JOB_ID" ] && [ $nostart -lt 3 ] && ! { [ -n "$L" ] && grep -aqE "(^|\\] )(LABEL=|T1205)|$FAULTS" "$L"; }; then
        nostart=$((nostart + 1))
        say "$A.$k job=$CHAIN_JOB_ID ended ${CHAIN_JOB_STATUS:-unknown} before our script ran (dropped from the line; no try, $nostart of 3)"
        sleep 120; continue
      fi
      started=1; break
    done
    [ $started = 1 ] || { say "arm $A: no job started in $t submits"; FAIL=12; break; }
    [ -n "$CHAIN_JOB_ID" ] || { say "$A.$k: no job id (rc=$rc): arm stops"; FAIL=12; break; }
    new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.ran 2>/dev/null && new=0
    echo "$CHAIN_JOB_ID" >> $D/$N.ran; mine=$((mine + 1))
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      say "device fault after our job $CHAIN_JOB_ID: chain stopped, no retry"
      FAIL=99; STOP=1; return 0
    fi
    why=; [ ! -s $R/out/$LABEL/stopped ] || why=" ($(head -c 300 $R/out/$LABEL/stopped | tr '\n' ' '))"
    if [ $new = 1 ]; then
      say "$A.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)$why"
      ttp note "task #1586: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $D/$N.log 2>&1 || true
    fi
    ttp progress report result --key "$A.$k" "blx04 job $CHAIN_JOB_ID ($LABEL) exit $CHAIN_JOB_EXIT: $(state)" >> $D/$N.log 2>&1 || true
    if [ "$CHAIN_JOB_EXIT" = 0 ]; then FAIL=0; break; fi
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ]; then
      FAIL=7; say "job $CHAIN_JOB_ID kept part of its plan (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): one more job goes on from the kept clips if one is left"
      [ $new = 0 ] || sleep 120  # users go first: the next job waits its turn
      continue
    fi
    FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: the arm stops, no retry"; break
  done
  say "arm $A done fail=$FAIL jobs=$(ran) of $MAXJOBS: $(state)"
  [ ! -f $D/rows1586.sh ] || [ $mine = 0 ] || bash $D/rows1586.sh $LABEL >> $D/$N.log 2>&1 || say "rows1586.sh $LABEL failed: see $N.log"
}

n=0; HELD=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; WORST=11; HELD=1; break; }
  sleep 120; done
if [ $HELD = 0 ]; then
  left=$(echo $ARMS | wc -w)
  for a in $ARMS; do
    left=$((left - 1)); arm $a $left
    [ $FAIL = 0 ] || WORST=$FAIL
    [ $STOP = 0 ] || break
  done
fi
T=$R/RESULT.txt.tmp
{ echo "CHAIN 1586 (tree $SHA_B, arms $ARMS)"; cat $D/$N.results 2>/dev/null
  echo "chain fail=$WORST (0 = every plan is kept) $(now)"; echo "CHAIN1586 DONE"; } > $T
mv $T $R/RESULT.txt
ENDED=1
say "chain done fail=$WORST"
