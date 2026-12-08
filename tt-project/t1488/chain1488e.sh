#!/bin/bash
# chain1488e.sh <10 s land head> <15 s land head>
# Task 1488's land-head chain, a copy of chain1488d.sh: the spec's "one 600 s preemptable blx04 job on that head,
# never 1200" for a land head whose product code differs from the device-tested head (coordinator update 10:16 EST
# 12-08: my commits sit on the ltx-rt tip 74111facfc6f, with task 1487's colour-trim files new under them).
# ONE blx04 job per land head, one at a time (600 s, preemptable):
#   on10t  <10 s land head> flashon10t  10 s first + last, served keys (floor on), 1 warm clip + 3 timed (44, 42, 43)
#   on15t  <15 s land head> flashon15t  15 s first + last, the same
# After each arm a model-free gate byte-compares its clips with the first tested head's (flashon1, flashon15: same
# request, seeds and noise) through post1488.py land, and writes under /home/smarton/fasth3/data/t1488/land:
#   tested-<10s|15s>.sha + row-<st>.txt   every timed clip kept (2 or more) is byte-identical in frames and audio:
#                                         the land head is device-tested, the picture rows carry over
#   tested-<st>.diff                      anything else, with the reason: a standard-tier run judges
# It ends by writing /home/smarton/fasth3/data/t1488/RESULTLAND.txt, whose last line is `CHAIN1488E DONE`.
#   ttp detach chain1488e --idle-ok "waits on the blx04 broker" -- bash tt-project/t1488/chain1488e.sh <H10> <H15>
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1488; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain1488e; S=$R/land; MAXJOBS=2; CAP=${CHAIN1488_CAP:-10}; OPT=-
HEAD=$(cat $R/tree-$(echo "${1:?head commit}" | cut -c1-12)/COMMIT 2>/dev/null); BASE=$(cat $R/tree-$(echo "${2:?base commit}" | cut -c1-12)/COMMIT 2>/dev/null)
[ -n "$HEAD" ] && [ -n "$BASE" ] || { echo "chain1488: no tree copy of $1 or of $2 under $R: run mktree1488.sh <commit> first"; exit 3; }
FP=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43
FP15=wex4s-n362-f6-e-s44,ex4s-n362-f6-e-s44,ex4s-n362-f6-e-s42,ex4s-n362-f6-e-s43
SP=whmos-n124-f8-t-s44,hmos-n124-f8-t-s44,wlmos-n124-f4-t-s44,lmos-n124-f4-t-s44
# One driver: a second call finds the first, waits for it to end and keeps its result: never two on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1488e.sh "; then
  echo "$N: driver $other already runs; waiting for it $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1488e.sh "; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
rm -f $R/RESULTLAND.txt
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=4
FAIL=0; STOP=0; nostart=0; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
# A driver ended from outside (a reboot, a kill) before its last line leaves 75, never a clean 0.
ENDED=0; trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $rc != 0 ] || [ $ENDED = 1 ] || rc=75; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
state() { echo "$(ls $R/out/$LABEL/*.json 2>/dev/null | grep -c . || true) clips kept under $LABEL"; }
ran() { sort -u $D/$N.$A.ran 2>/dev/null | grep -c . || true; }
ran_all() { cat $D/$N.*.ran 2>/dev/null | sort -u | grep -c . || true; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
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
    ttp note "LINE: task #1488 $A: blx04 job $id ($LABEL on $TREE ${SHA:0:12}; plan $PLAN; optional $OPT) submitted $(now), place $(place "$id") in line, 600 s preemptable; ahead of it: $(ahead "$id")" >> $D/$N.log 2>&1 || true
  else
    # refused or made to wait: the exact reason in a note at once, each new reason once
    why=$(printf '%s\n' "$out" | grep -v '^$' | tail -3 | tr '\n' ' ' | cut -c1-500)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      printf '%s' "$why" > $D/$N.refused
      ttp note "task #1488 $A: submit of the $LABEL job refused or waiting $(now) (rc $rc): $why; the chain retries every 60 s" >> $D/$N.log 2>&1 || true
    fi
  fi
  return $rc
}
ahead() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0; q = 1; next } /^RECENT/ { q = 0 } r && $1 ~ /^[0-9]+$/ { s = s " running " $1 " (" cmd($0) ")" } q && $2 ~ /^[0-9]+$/ { if ($2 == id) q = 0; else s = s " queued " $2 " (" cmd($0) ")" } END { print (s == "" ? " nothing" : s) } function cmd(l,   m) { if (match(l, /(quad|sulphur|t[0-9][0-9][0-9]+)/)) return substr(l, RSTART, RLENGTH); return "another job" }'; }

# arm <name> <commit> <label> <plan> <what>: task 1474's loop for one arm. Sets AFAIL (0 the plan is kept).
arm() {
  A=$1; SHA=$2; LABEL=$3; PLAN=$4; TREE=$5; AFAIL=0
  local k=0 spec=$D/spec-$A.txt t started rc L hold n new ev why
  printf 'ID=flash-t1488-%s\nTASK=t1488\nCONFIG=flash-t1488-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1488.sh %s %s 570 %s %s\n' \
    $A $LABEL $R $P/t636/env636.yaml $D $SHA $LABEL "$PLAN" "$OPT" > $spec.tmp && mv $spec.tmp $spec
  while :; do
    [ "$(ran)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS of $A reached: $(state)"; AFAIL=16; break; }
    [ "$(ran_all)" -lt "$CAP" ] || { say "job cap $CAP of the chain reached: $(state)"; AFAIL=17; break; }
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
    while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
      t=$((t + 1)); k=$((k + 1))
      bash $D/run1488.sh $SHA $LABEL check "$PLAN" "$OPT" >> $D/$N.log 2>&1 || { say "$A.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; AFAIL=13; return 0; }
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
    [ $started = 1 ] || { say "$A: no job started in $t submits"; AFAIL=12; break; }
    [ -n "$CHAIN_JOB_ID" ] || { say "$A.$k: no job id (rc=$rc): arm stops"; AFAIL=12; break; }
    new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.$A.ran 2>/dev/null && new=0
    echo "$CHAIN_JOB_ID" >> $D/$N.$A.ran
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      say "device fault after our job $CHAIN_JOB_ID: chain stopped, no retry"
      AFAIL=99; STOP=1; return 0
    fi
    why=; [ ! -s $R/out/$LABEL/stopped ] || why=" ($(head -c 300 $R/out/$LABEL/stopped | tr '\n' ' '))"
    if [ $new = 1 ]; then
      say "$A.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)$why"
      ttp note "task #1488 $A: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $D/$N.log 2>&1 || true
    fi
    ttp progress report result --key "$A.$k" "blx04 job $CHAIN_JOB_ID ($LABEL) exit $CHAIN_JOB_EXIT: $(state)" >> $D/$N.log 2>&1 || true
    [ "$CHAIN_JOB_EXIT" != 0 ] || break
    if [ "$CHAIN_JOB_EXIT" = 7 ]; then AFAIL=7; say "job $CHAIN_JOB_ID kept part of its plan: no second job (one job ordered), the kept clips are read"; break; fi
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
      say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): retried once if a job is left"
      [ $new = 0 ] || sleep 120  # users go first: the next job waits its turn
      continue
    fi
    AFAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: arm $A stops, no retry"; break
  done
  say "arm $A done fail=$AFAIL jobs=$(ran): $(state)"
}

# gate <10s|15s> <land head> <label> <reference label>: the model-free verdict of one arm.
gate() {
  local st=$1 sha=$2 label=$3 ref=$4 out=$R/READLAND-$1.txt tot n k row why=
  rm -f $S/tested-$st.sha $S/tested-$st.diff $S/row-$st.txt
  PYTHONDONTWRITEBYTECODE=1 $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python $D/post1488.py land $label $ref > $out.tmp 2>&1
  mv $out.tmp $out
  tot=$(grep 'TOTAL LAND vs REF: ' $out | tail -1)
  n=$(printf '%s' "$tot" | sed -n 's/.*: \([0-9][0-9]*\) clips in both.*/\1/p'); k=$(printf '%s' "$tot" | sed -n 's/.*byte-identical in \([0-9][0-9]*\)$/\1/p')
  row=$(grep '^LANDROW ' $out | tail -1)
  [ $AFAIL = 0 ] || [ $AFAIL = 7 ] || why="the arm ended with fail=$AFAIL"
  [ -n "$why" ] || { [ -n "$n" ] && [ -n "$k" ] && [ "$n" -ge 2 ] && [ "$n" = "$k" ]; } || why="byte compare: ${tot:-no TOTAL line in $out}"
  [ -n "$why" ] || printf '%s\n' "$row" | grep -q "trees=$sha " || why="the clips under $label are not all of $sha: $row"
  if [ -n "$why" ]; then
    printf '%s\n%s\n' "$why" "$row" > $S/tested-$st.diff.tmp && mv $S/tested-$st.diff.tmp $S/tested-$st.diff
    say "gate $st: NOT carried over: $why"
  else
    printf 'device-tested again on the exact land head %s (blx04 job %s, 600 s): %s s a call (mean %s, host load up to %s), frames and audio byte-identical %s of %s with the clips of the first tested head\n' \
      "${sha:0:12}" "$(printf '%s' "$row" | sed -n 's/.* jobs=\([^ ]*\) .*/\1/p')" "$(printf '%s' "$row" | sed -n 's/.* calls=\([^ ]*\) .*/\1/p' | sed 's|/| / |g')" \
      "$(printf '%s' "$row" | sed -n 's/.* mean=\([^ ]*\) .*/\1/p')" "$(printf '%s' "$row" | sed -n 's/.* load1max=\([^ ]*\)$/\1/p')" "$k" "$n" > $S/row-$st.txt.tmp && mv $S/row-$st.txt.tmp $S/row-$st.txt
    echo $sha > $S/tested-$st.sha.tmp && mv $S/tested-$st.sha.tmp $S/tested-$st.sha
    say "gate $st: $(cat $S/row-$st.txt)"
  fi
  ttp note "task #1488 gate $st: $(cat $S/row-$st.txt 2>/dev/null || echo "not carried over: $why")" >> $D/$N.log 2>&1 || true
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; STOP=1; break; }
  sleep 120; done
SUMMARY=
while read -r a sha label plan st ref what <&3; do
  [ $STOP = 0 ] || { SUMMARY="$SUMMARY $a=not-run"; echo "arm $a did not run (the chain stopped, fail=$FAIL)" > $S/tested-$st.diff; continue; }
  arm $a $sha $label $plan "$what"
  SUMMARY="$SUMMARY $a=$AFAIL"; [ $AFAIL = 0 ] || FAIL=$AFAIL
  gate $st $sha $label $ref
done 3<<EOF
on10t $HEAD flashon10t $FP 10s flashon1 Flash 10 s first + last on the 10 s land head, served keys (floor on)
on15t $BASE flashon15t $FP15 15s flashon15 Flash 15 s first + last on the 15 s land head, served keys (floor on)
EOF
T=$R/RESULTLAND.txt.tmp
{ echo "CHAIN E (land heads $HEAD, $BASE): the ON arm of each cell on its exact land head, byte-compared with the first tested head's clips"
  cat $D/$N.results 2>/dev/null
  echo "arms (0 = the plan is kept):$SUMMARY; chain fail=$FAIL $(now)"; echo "CHAIN1488E DONE"; } > $T
mv $T $R/RESULTLAND.txt
ENDED=1
say "chain done fail=$FAIL:$SUMMARY"
