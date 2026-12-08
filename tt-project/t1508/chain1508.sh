#!/bin/bash
# chain1508.sh <steps file> [<name>]
# Task #1508's chain driver, from task 1442's chain1442.sh: the jobs of a steps file on blx04's broker, one after
# another. A step is one line "label|budget|plan" (label ML, 2pL3 or 2pLs3; budget at most 570; plan = the driver's
# tokens, comma separated; blank lines and # lines are skipped). Each step is one job: run1508.sh <label> <budget>
# <plan>, 600 s, preemptable, submitted by blx04-submit.sh through chain_job (harness/templates/chain/chainlib.sh).
# <name> (default: the steps file's name without its ending) names the chain's files in this folder: <name>.state
# (chain_job's record of every submit: a relaunch with the same steps file adopts a job that is queued or running
# and replays one that ended, it never submits a step twice), <name>.log, <name>.results (one line per event),
# <name>.done (the exit code), <name>.steps (the steps as first given: a later launch may only add steps at the end).
# The task's cap: 4 jobs over every launch and every chain. jobs.count holds the jobs submitted so far (jobs.list
# names them); a launch whose new steps would pass 4 is refused before anything is submitted (exit 3), and no submit
# is made at 4. Every job the broker took counts, also one cancelled in the queue. A step whose clips are all kept
# already is skipped and uses no job.
# After a job (task 1442's convention, without its automatic extra jobs: the cap leaves none):
#   exit 0                         the plan is kept: the next step. (Exit 0 with a clip of the plan failed, a
#                                  <clip>.error and no <clip>.json: the chain stops, exit 6.)
#   exit 7, not preempted/killed   the run script ended by its own clock with part of the plan (the ML job that
#                                  converts and writes the weight leaf ends so): the next step. No resume job is
#                                  added: a resume is a line of its own in the steps file. (ML with its leaf still
#                                  not written: the chain stops, exit 15.)
#   a device fault in the broker's log of the job: the chain stops, exit 99.
#   preempted, killed, cancelled or expired in the queue: the chain stops, exit 12. No retry.
#   any other exit (6 the test failed, 2/3 bad input, unknown to the broker): the chain stops, exit 1.
# Other exits: 2 bad call or steps file, 13 run1508.sh's input check failed, 11 blx04 not healthy for 8 h or the
# submit refused 1000 times, 14 an earlier driver died inside a submit (resolve by hand as the log says; the job it
# reserved stays counted) or a failed submit named a job (<name>.unclear), 18 the broker could not be reached. To go on after a stop: a new steps file under a new
# name with the steps still wanted; the count carries over.
# Do not run two chains with steps of the same label at once: they share /home/smarton/fasth3/data/t1508/out/<label>.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project
RO=/home/smarton/fasth3/data/t1508; R=/home/smarton/fasth3/data/t1442
F=${1:?steps file (lines label|budget|plan)}; [ -f "$F" ] || { echo "chain1508: no steps file $F"; exit 2; }
N=${2:-$(basename "$F")}; N=${N%.*}
case $N in '' | *[!A-Za-z0-9_-]*) echo "chain1508: bad chain name '$N' (letters, digits, _ and - only)"; exit 2 ;; esac
[ ! -s $D/$N.unclear ] || { echo "chain1508: $D/$N.unclear: an earlier submit of chain $N may have left a job; look, then remove the file"; exit 14; }
CAP=4; COUNT=$D/jobs.count; TREE="ltx-rt"; SHA=$(cat $R/tree-74d30a3909cd/COMMIT 2>/dev/null)
MLLEAF=$RO/dit_cache-v1nm025/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
mapfile -t STEPS < <(grep -vE '^[[:space:]]*(#|$)' "$F" | tr -d ' \t\r')
[ ${#STEPS[@]} -ge 1 ] || { echo "chain1508: no step in $F"; exit 2; }
for s in "${STEPS[@]}"; do
  IFS='|' read -r l b p extra <<< "$s"
  case $l in ML | 2pL3 | 2pLs3) ;; *) echo "chain1508: bad label in step '$s'"; exit 2 ;; esac
  case $b in '' | *[!0-9]*) echo "chain1508: bad budget in step '$s'"; exit 2 ;; esac
  [ "$b" -ge 1 ] && [ "$b" -le 570 ] || { echo "chain1508: budget over 570 in step '$s'"; exit 2; }
  case $p in '' | *[!A-Za-z0-9,-]*) echo "chain1508: bad plan in step '$s'"; exit 2 ;; esac
  [ -z "$extra" ] || { echo "chain1508: more than three fields in step '$s'"; exit 2; }
done
# One driver a chain: a second call for the same name finds that driver, waits for it to end and keeps its result:
# never two drivers on one state file.
PIDF=$D/$N.pid; other=$(cat $PIDF 2>/dev/null || true)
if [ -n "$other" ] && [ "$other" != $$ ] && tr '\0' ' ' 2>/dev/null < /proc/$other/cmdline | grep -q "chain1508.sh"; then
  echo "$N: driver $other of this chain already runs; waiting for it $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.log
  while tr '\0' ' ' 2>/dev/null < /proc/$other/cmdline | grep -q "chain1508.sh"; do sleep 20; done
  rc=$(cat $D/$N.done 2>/dev/null || true); case $rc in '' | *[!0-9]*) rc=1 ;; esac
  exit $rc
fi
echo $$ > $PIDF
SAVED=$D/$N.steps
if [ -s $SAVED ]; then
  [ "$(printf '%s\n' "${STEPS[@]}" | head -n "$(grep -c . $SAVED)")" = "$(cat $SAVED)" ] || {
    echo "chain1508: $F no longer starts with the steps chain $N was given ($SAVED): use a new name"; exit 2; }
fi
printf '%s\n' "${STEPS[@]}" > $SAVED.tmp && mv $SAVED.tmp $SAVED || exit 2
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; mv -f "$M" "$M.old" 2>/dev/null || true
# one submit a chain_job call: the loop below retries a refused submit itself, so it sees the job cap between tries
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1; CHAIN_SUBMIT_WAIT=0; CHAIN_PLAN=${#STEPS[@]}
touch $CHAIN_STATE || exit 2
FAIL=0; FAULTS='fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl'
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"; exit $rc' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
state() { echo "$(ls $O/*.json 2>/dev/null | grep -c . || true) clips kept under $LABEL"; }
last_of() { _chain_last "$1" 2>/dev/null | cut -f2 || true; }   # the last recorded event of a step: pending, refused, job, end or nothing
# the job counter: an unreadable count reads as over the cap (nothing is submitted)
count() { local c; c=$(cat $COUNT 2>/dev/null || true); case $c in '') echo 0 ;; *[!0-9]*) echo 99 ;; *) echo "$c" ;; esac; }
reserve() { ( flock 8 || exit 3; c=$(count); [ "$c" -lt $CAP ] || exit 3; echo $((c + 1)) > $COUNT.tmp && mv $COUNT.tmp $COUNT ) 8> $COUNT.lock; }
release() { ( flock 8 || exit 3; c=$(count); [ "$c" -ge 1 ] && [ "$c" -le $CAP ] && echo $((c - 1)) > $COUNT.tmp && mv $COUNT.tmp $COUNT ) 8> $COUNT.lock; }
kept() { local t; for t in ${PLAN//,/ }; do [ -e $O/$LABEL-$t.json ] || return 1; done; return 0; }   # every clip of the step's plan has its record
failed_clips() { local t; for t in ${PLAN//,/ }; do [ -e $O/$LABEL-$t.json ] || [ ! -e $O/$LABEL-$t.error ] || printf '%s ' "$t"; done; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE "$FAULTS" "$L"; then
    grep -aE "$FAULTS" "$L" | head -3; return 0; fi
  return 1
}
place() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { print $1; f = 1; exit } END { if (!f) print "0 (running or ended)" }'; }
ahead() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0; q = 1; next } /^RECENT/ { q = 0 } r && $1 ~ /^[0-9]+$/ { s = s " running " $1 " (" cmd($0) ")" } q && $2 ~ /^[0-9]+$/ { if ($2 == id) q = 0; else s = s " queued " $2 " (" cmd($0) ")" } END { print (s == "" ? " nothing" : s) } function cmd(l,   m) { if (match(l, /(quad|sulphur|t[0-9][0-9][0-9]+)/)) return substr(l, RSTART, RLENGTH); return "another job" }'; }
submit() {  # <spec>: takes one of the task's 4 jobs, then the submit script; a note the moment the broker has the job
  local out rc=0 id why
  reserve || { echo "the cap of $CAP jobs of task 1508 is reached ($(count) in $COUNT): not submitted"; return 3; }
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  if [ -n "$id" ]; then
    echo "$(date '+%F %T') $key job $id $LABEL $PLAN" >> $D/jobs.list
    : > $D/$N.refused
    ttp note "LINE: task #1508 $key: blx04 job $id ($LABEL on $TREE ${SHA:0:12}; plan $PLAN) submitted $(now), place $(place "$id") in line, 600 s preemptable; ahead of it: $(ahead "$id")" >> $D/$N.log 2>&1 || true
    rc=0
  else
    # no job: the place under the cap is given back, unless the broker's answer names a job after all
    # (then the chain stops: whether the broker holds a job of ours is for a person to say, see $N.unclear)
    if printf '%s\n' "$out" | grep -qE 'Job [0-9]+'; then
      echo "$(date '+%F %T') $key the submit failed (rc $rc) but its output names a job: the count keeps it" | tee $D/$N.unclear >> $D/jobs.list
    else release; fi
    # refused or made to wait: the exact reason in a note at once, each new reason once
    why=$(printf '%s\n' "$out" | grep -v '^$' | tail -3 | tr '\n' ' ' | cut -c1-500)
    if [ "$why" != "$(cat $D/$N.refused 2>/dev/null)" ]; then
      printf '%s' "$why" > $D/$N.refused
      ttp note "task #1508 $key: submit of the $LABEL job refused or waiting $(now) (rc $rc): $why; the chain retries every 60 s" >> $D/$N.log 2>&1 || true
    fi
    [ $rc != 0 ] || rc=1
  fi
  return $rc
}
# the cap, before anything else: the steps that would still need a job
need=0; i=0
for s in "${STEPS[@]}"; do
  i=$((i + 1)); IFS='|' read -r LABEL BUDGET PLAN <<< "$s"; O=$RO/out/$LABEL
  case "$(last_of $N.$i)" in job | end | pending) ;; *) kept || need=$((need + 1)) ;; esac
done
used=$(count)
if [ $((used + need)) -gt $CAP ]; then
  echo "chain1508: refused: $used jobs are used ($COUNT) and $F needs $need more: over the task's cap of $CAP"
  LABEL=-; O=$RO/out; say "$N refused: $used jobs used, $need more wanted, cap $CAP: nothing submitted"; exit 3
fi
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; exit 11; }
  sleep 120; done
i=0
for s in "${STEPS[@]}"; do
  i=$((i + 1)); IFS='|' read -r LABEL BUDGET PLAN <<< "$s"; key=$N.$i; O=$RO/out/$LABEL
  case "$(last_of $key)" in
  job | end | pending) ;;   # a recorded submit: chain_job adopts or replays it
  *)
    if kept; then say "$key ($LABEL): every clip of its plan is already kept: no job"; continue; fi
    bash $D/run1508.sh $LABEL check "$PLAN" >> $D/$N.log 2>&1 || { say "$key input check failed (nothing submitted): $(tail -1 $D/$N.log | cut -c1-300)"; FAIL=13; break; } ;;
  esac
  spec=$D/spec-$N-$i.txt
  printf 'ID=t1508-%s-%s\nTASK=t1508\nCONFIG=t1508-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1508.sh %s %s %s\n' \
    $N $i $LABEL $RO $P/t636/env636.yaml $D $LABEL $BUDGET "$PLAN" > $spec.tmp && mv $spec.tmp $spec || { say "$key: the spec could not be written"; FAIL=2; break; }
  tries=0; rc=0
  while :; do
    case "$(last_of $key)" in
    job | end | pending) ;;
    *) [ "$(count)" -lt $CAP ] || { say "$key ($LABEL): the cap of $CAP jobs is reached ($(count) in $COUNT): not submitted, chain stops"; FAIL=3; break 2; } ;;
    esac
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=
    rc=0; chain_job $key submit $spec < /dev/null || rc=$?
    [ $rc = 11 ] || break
    [ ! -s $D/$N.unclear ] || { say "$key: $(head -c 300 $D/$N.unclear): chain stops, no second submit"; FAIL=14; break 2; }
    tries=$((tries + 1)); [ $tries -lt 1000 ] || { say "$key: the submit was refused $tries times: chain stops"; FAIL=11; break 2; }
    sleep 60
  done
  id=$CHAIN_JOB_ID; st=${CHAIN_JOB_STATUS:-unknown}; ex=${CHAIN_JOB_EXIT:--}
  [ $rc != 14 ] || { say "$key: an earlier driver died inside its submit call and its job was not found: resolve by hand (see $D/$N.log); chain stops"; FAIL=14; break; }
  [ $rc != 255 ] || { say "$key: job ${id:-?}: the broker could not be reached; the job stays recorded, a relaunch adopts it"; FAIL=18; break; }
  [ -n "$id" ] || { say "$key: no job id (rc=$rc): chain stops"; FAIL=12; break; }
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  new=1; grep -qx "$id" $D/$N.ran 2>/dev/null && new=0
  echo "$id" >> $D/$N.ran
  if ev=$(device_fault_after "$id" $([ $new = 0 ] && echo 0 || { [ "$ex" = 0 ] && echo 5 || echo 60; })); then
    printf 'job %s: %s\n' "$id" "$ev" > $D/$N.safety_stop
    say "device fault after our job $id: stopped, no retry"
    FAIL=99; break
  fi
  ours=no; [ -z "$L" ] || ! grep -aqE '(^|\] )(LABEL=|T1508)' "$L" || ours=yes   # did our run script print a line
  why=; [ ! -s $O/stopped ] || why=" ($(head -c 300 $O/stopped | tr '\n' ' '))"
  if [ $new = 1 ]; then
    say "$key job=$id status=$st exit=$ex rc=$rc box=blx04: $(state)$why"
    ttp note "task #1508 $key: blx04 job $id ($LABEL) ended $(now), exit $ex ($st): $(state)$why; $(count) of $CAP jobs used" >> $D/$N.log 2>&1 || true
  fi
  ttp progress report result --key "$key" "blx04 job $id ($LABEL) exit $ex: $(state)" >> $D/$N.log 2>&1 || true
  if [ "$st" = expired ] || { [ "$st" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; }; then
    say "job $id never started ($st in the queue): it is counted in $COUNT all the same; chain stops, no retry"; FAIL=12; break
  fi
  if [ "$ex" = 0 ]; then
    bad=$(failed_clips)
    [ -z "$bad" ] || { say "job $id ended 0 but these clips of its plan failed (see $O/*.error): $bad: chain stops"; FAIL=6; break; }
    continue
  fi
  if [ "$st" = killed ] || [ "$st" = preempted ]; then
    say "job $id ended by a preempt or a kill (status $st exit $ex): chain stops, no retry (the job is counted)"; FAIL=12; break
  fi
  if [ "$ex" = 7 ]; then
    if [ $LABEL = ML ] && [ ! -e $MLLEAF ]; then
      say "job $id ended by its clock and the ML weight leaf is still not written: chain stops (the next ML job would convert again)"; FAIL=15; break
    fi
    say "job $id ended by its own clock with part of its plan (exit 7): the next step goes on; no resume job is added"
    continue
  fi
  say "job $id ended $ex ($st; our run script printed a line: $ours): chain stops, no retry"; FAIL=1; break
done
LABEL=-; say "chain $N done fail=$FAIL: $(count) of $CAP jobs used"
exit $FAIL
