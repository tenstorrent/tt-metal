#!/bin/bash
# chain1473.sh <name> <sparse|dense> <clip seconds> [<clip seconds> ...]
# Task #1473 (HyperFlow Flash timings with the author's own branch and bench test; message ids 3970 and 3774), on the
# pattern of task #1445's chain1445.sh. One job at a time on blx04's broker: run1473.sh <commit> <arm> 570 <seconds>
# (600 s, preemptable). The clip lengths run in the order given; a job that timed part of a length's cells (exit 7),
# or that a preempt or a kill ended, is followed by one more that goes on from his own jsonl, while the caps allow.
# A job cancelled or expired in the queue never started and is no try; nor is one the broker ended or lost before our
# script printed a line, up to 3 times a chain. After each job the rows are rebuilt (CPU, standard library only).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1473; P=/home/smarton/fasth3/tt-metal/tt-project
T=/home/smarton/fasth3/private/flash/timings
N=${1:?name}; ARM=${2:?arm}; shift 2; [ $# -ge 1 ] || { echo "no clip lengths"; exit 2; }
SHA=4bf18ea1f1538661292cdb6167b1870b8fb50eb4; SEGCAP=${T1473_SEGCAP:-7}; CAP=${T1473_CAP:-24}
case $ARM in sparse | dense) ;; *) echo "unknown arm $ARM"; exit 2 ;; esac
# One driver a chain: a second call for the same name waits for the first and keeps its result.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1473.sh $N "; then
  echo "$N: driver $other of this chain already runs; waiting for it $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.log
  while tr '\0' ' ' < /proc/$other/cmdline 2>/dev/null | grep -q "chain1473.sh $N "; do sleep 20; done
  exit 0
fi
echo $$ > $PIDF
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0; nostart=0; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
# A killed driver (host shutdown, a stop by its process group) writes no end marker: run 5466 found s.done and
# d.done at 0 after the reboot of 21:31 PST 12-07 with the 15 s cells not run.
KILLED=0; trap 'KILLED=1; exit 143' TERM HUP INT
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; [ $KILLED = 1 ] || echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
runs() { local n; n=$(grep -c . $R/out/$ARM/bench/fl2va.jsonl 2>/dev/null) || true; echo ${n:-0}; }
state() { echo "$(runs) timed runs kept in the $ARM arm"; }
ran() { sort -u $D/$N.ran-$1 2>/dev/null | grep -c . || true; }
ran_all() { cat $D/*.ran-* 2>/dev/null | sort -u | grep -c . || true; }
rows() { flock $D/rows.lock $P/harness/bin/fasth3-cpu python3 -I $D/rows1473.py $R $T >> $D/$N.log 2>&1 || echo "rows1473.py failed" >> $D/$N.log; }
# Before every submit, on CPU: the input paths, the env file parsed, and the job's exact test id collected in the same
# tree and environment as one test (coordinator's update of 20:15 PST 12-07: jobs 763 and 764 died in 5.5 s after a
# wait of 995 s on an id that did not collect).
preflight() {
  local out
  bash $D/run1473.sh $SHA $ARM check $DUR >> $D/$N.log 2>&1 || return 1
  python3 -I -c 'import sys, yaml; d = yaml.safe_load(open(sys.argv[1])); assert isinstance(d, dict) and d and all(isinstance(k, str) and isinstance(v, str) for k, v in d.items()), d' \
    $P/t636/env636.yaml >> $D/$N.log 2>&1 || { echo "preflight: env file $P/t636/env636.yaml does not parse to a map of strings" >> $D/$N.log; return 1; }
  grep -q "^CMD=bash $D/run1473.sh $SHA $ARM 570 $DUR\$" $spec || { echo "preflight: the spec's command is not the one checked" >> $D/$N.log; return 1; }
  out=$(T1473_COLLECT_ARCH=blackhole flock $D/rows.lock timeout 300 $P/harness/bin/fasth3-cpu bash $D/run1473.sh $SHA $ARM collect $DUR 2>&1 | tail -c 1500)
  echo "$out" >> $D/$N.log
  echo "$out" | grep -aqF '<Function test_flash_bench[blackhole-4x8]>' && echo "$out" | grep -aq ' 1 selected' ||
    { echo "preflight: the job's test id does not collect as exactly one test" >> $D/$N.log; return 1; }
  echo "preflight ok: $ARM $DUR s (inputs, env file, 1 test collected) $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.log
}
rows_note() {  # one part of the ROWS note, once, and only when its arm has rows
  local part=$1
  [ ! -e $D/note-$part.posted ] && [ "$(runs)" -gt 0 ] && [ -s $T/NOTE-$part.txt ] || return 0
  ttp note "$(head -c 1099 $T/NOTE-$part.txt)" >> $D/$N.log 2>&1 && date > $D/note-$part.posted || true
}
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE "$FAULTS" "$L"; then grep -aE "$FAULTS" "$L" | head -3; return 0; fi
  return 1
}
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
place() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { print $1; f = 1; exit } END { if (!f) print "0 (running or ended)" }'; }
submit() {  # the submit script; a refusal's reason goes in a note at once, each new reason once
  local out rc=0 id why
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  if [ -n "$id" ]; then
    : > $D/$N.refused
    echo "$N: job $id ($ARM, $DUR s cells) submitted $(now), place $(place "$id") in line" >> $D/$N.log
  else
    why=$(printf '%s\n' "$out" | grep -v '^$' | tail -3 | tr '\n' ' ' | cut -c1-500)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      printf '%s' "$why" > $D/$N.refused
      echo x >> $D/$N.refusals; [ "$(grep -c . $D/$N.refusals)" -le 4 ] || return $rc  # at most 4 such notes a chain
      ttp note "task #1473 $N: submit of the $ARM $DUR s job refused or waiting $(now) (rc $rc): $why; the chain retries every 60 s" >> $D/$N.log 2>&1 || true
    fi
  fi
  return $rc
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
k=$(cut -f1 $CHAIN_STATE 2>/dev/null | grep -E "^$N\.[0-9]+$" | sort -u | grep -c . || true); k=${k:-0}
# a key a stop left without its end is taken up again by chain_job, not submitted twice
case "$(tail -1 $CHAIN_STATE 2>/dev/null | cut -f2)" in job | pending) k=$((k - 1)) ;; esac
for DUR in "$@"; do
  SEG=$D/$N.seg-$DUR.done
  [ ! -e $SEG ] || continue
  spec=$D/spec-$N-$DUR.txt
  printf 'ID=flash-t1473-%s-%s\nTASK=t1473\nCONFIG=flash-t1473-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1473.sh %s %s 570 %s\n' \
    $N $DUR $ARM $R $P/t636/env636.yaml $D $SHA $ARM $DUR > $spec.tmp && mv $spec.tmp $spec
  while :; do
    [ "$(ran $DUR)" -lt "$SEGCAP" ] || { say "job cap $SEGCAP of $N at $DUR s reached: $(state)"; FAIL=16; break 2; }
    [ "$(ran_all)" -lt "$CAP" ] || { say "job cap $CAP of the task reached: $(state)"; FAIL=17; break 2; }
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
    while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
      t=$((t + 1)); k=$((k + 1))
      preflight || { say "$N.$k preflight failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; exit 0; }
      rc=0; chain_job $N.$k submit $spec < /dev/null || rc=$?
      L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
      if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
        hold=$(running_id); n=0
        say "$N.$k job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
        while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
        continue
      fi
      if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$N.$k job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
      # ended with no line of our run script in its log and no device fault: it never started (dropped from the line).
      # The broker log prefixes each line of ours with "[HH:MM:SS] [stdout] ".
      if [ "$CHAIN_JOB_EXIT" != 0 ] && [ -n "$CHAIN_JOB_ID" ] && [ $nostart -lt 3 ] && ! { [ -n "$L" ] && grep -aqE "(^|\\] )T1473|$FAULTS" "$L"; }; then
        nostart=$((nostart + 1))
        say "$N.$k job=$CHAIN_JOB_ID ended ${CHAIN_JOB_STATUS:-unknown} before our script ran (dropped from the line; no try, $nostart of 3)"
        sleep 120; continue
      fi
      started=1; break
    done
    [ $started = 1 ] || { say "$N: no job started in $t submits"; FAIL=12; break 2; }
    [ -n "$CHAIN_JOB_ID" ] || { say "$N.$k: no job id (rc=$rc): chain stops"; FAIL=12; break 2; }
    new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.ran-$DUR 2>/dev/null && new=0
    echo "$CHAIN_JOB_ID" >> $D/$N.ran-$DUR
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
      FAIL=99; exit 0
    fi
    rows
    why=$([ -n "$L" ] && grep -aE '\] T1473 (more to do|out of time|done)|T1473_(REFUSED|PYTEST_FAIL)' "$L" | tail -1 | sed 's/^.*\] //' | cut -c1-260 || true)
    if [ $new = 1 ]; then
      say "$N.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04 $DUR s: $(state) | $why"
      ttp note "task #1473 $N: blx04 job $CHAIN_JOB_ID ($ARM, $DUR s cells, the author's branch and bench test) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state). $why" >> $D/$N.log 2>&1 || true
    fi
    ttp progress report result --key "$N.$k" "blx04 job $CHAIN_JOB_ID ($ARM $DUR s) exit $CHAIN_JOB_EXIT: $(state)" >> $D/$N.log 2>&1 || true
    [ "$CHAIN_JOB_EXIT" != 0 ] || break
    if [ "$CHAIN_JOB_EXIT" = 7 ]; then continue; fi
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
      say "job $CHAIN_JOB_ID $CHAIN_JOB_STATUS: one more job goes on from his jsonl"; sleep 120; continue
    fi
    # his own assert that a timed run compiled nothing: from here the arm records such runs with their count
    if [ ! -e $D/soft-$ARM ] && [ -n "$L" ] && grep -aq 'compiled programs after warmup' "$L"; then
      grep -a 'compiled programs after warmup' "$L" | head -1 | cut -c1-400 > $D/soft-$ARM
      say "job $CHAIN_JOB_ID: a timed run compiled programs (his assert); the $ARM arm goes on recording such runs with their count"
      continue
    fi
    say "job $CHAIN_JOB_ID failed (exit $CHAIN_JOB_EXIT): the chain stops, later clip lengths not run"; FAIL=1; break 2
  done
  date > $SEG
  say "$N: the $DUR s cells of the $ARM arm are timed: $(state)"
  ttp obligation progress o569 "task 1473 $N: the $ARM $DUR s cells of the author's bench test timed on blx04 (job $CHAIN_JOB_ID); rows in $T/ROWS-author.md" >> $D/$N.log 2>&1 || true
  [ "$ARM-$DUR" != sparse-10 ] || rows_note 1
  # the sparse chain ended without its 10 s cells: the first part is the dense arm's
  if [ "$ARM-$DUR" = dense-10 ] && [ -e $D/s.done ] && [ ! -e $D/s.seg-10.done ]; then rows_note 1; fi
done
rows
[ $ARM = sparse ] && rows_note 2 || rows_note 3
say "chain done fail=$FAIL: $(state)"
