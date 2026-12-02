#!/bin/bash
# t1108 chain (repainted background, the tt-metal main row): the start-frame clips of case ex4, seeds 42, 43, 44, from
# the main build, as blx04 broker jobs of run1108.sh: one job in the queue at a time, one model load a job, a cut job
# continued by the next one. Arm order: Mystic 0.25, 10Eros-Max Turbo, HyperFlow, LightX2V.
# Job cap: 6 started jobs in all (4 plus one retry, plus one for HyperFlow seeds 43 and 44: the 19:45 PST 12-01 update;
# 600 s each; never 1200). Which arm the next job goes to:
#   0. the arm named in <name>.prefer while it has fewer than 3 clips and fewer than 2 jobs (run 4069, 19:25 PST 12-01:
#      lx, the last job: its weights are cached, so one job can give all 3 clips; HyperFlow's load takes 381 s);
#   1. Mystic, then Turbo, while it has no clip (at most 3 jobs each): seed 42 of this pair is the question;
#   2. else the first arm in order with fewer than 2 clips and fewer than 2 jobs;
#   3. else the first arm in order with fewer than 3 clips and fewer than 3 jobs.
# After a job that left new clips: post1108.sh on the CPU in the background (stream export, bgkept, strips, sheets, one
# result note per arm). A job that fails for another reason than time or a preempt stops the chain: the task looks first.
#   chain1108.sh <commit> [name]   launched with: ttp detach <name> --idle-ok "waits on the blx04 broker" -- ...
# Results: <name>.results (PST); post1108.<label>.posted once that arm's numbers are out; <name>.done = exit code.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1108; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; N=${2:-chain1108}; CAP=6
export FH_URGENT_TASK=t1108
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=5
JOBS=$D/$N.jobs; touch $JOBS
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; wait; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
clips() { ls $R/out/${SHA:0:12}-$1/*.mp4 2>/dev/null | grep -vc tmp || true; }
started() { sort -u $JOBS | grep -c . || true; }
cell() { case $1 in m025) echo mystic8-main ;; v1t) echo turbo8-main ;; hf) echo hyperflow-main ;; lx) echo lightx2v-main ;; esac; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
# the CPU side of one arm, in the background, one at a time
post() {
  local L=$1
  flock $D/$N.post.lock bash $D/post1108.sh "$SHA" $L >> $D/$N.log 2>&1 || say "post $L ended $? (see post1108.$L.log)"
  say "post $L: $(cat $D/post1108.$L.posted 2>/dev/null || echo not posted)"
}
posted() { awk '{ print $3 }' $D/post1108.$1.posted 2>/dev/null || true; }
# The sweep goes first (update of 15:55 PST 12-01): after a job of ours ended, the next one is submitted only once a
# job of task #1109 is queued or running on blx04 or has ended since; after 30 minutes with none, submit and say so.
sweep_rows() { timeout 40 tt-device-mcp status 2>/dev/null | awk '/^RECENT/ { r = 1; print "read ok"; next } r && $3 ~ /^[0-9]+$/ && /t1109|run1109/ { print $3, $8 }'; }
gate() {
  local old= rows n id st last
  last=$(awk -F'\t' '$2 == "job" { id = $3 } END { print id }' "$CHAIN_STATE"); last=$((10#${last:-0}))  # our last job: a sweep job submitted after it counts
  n=$(( ($(date +%s) - $(stat -c %Y "$CHAIN_STATE")) / 60 )); [ $n -ge 0 ] || n=0  # minutes since our last job ended
  while [ $n -lt 30 ]; do
    rows=$(sweep_rows)
    if [[ "$rows" == "read ok"* ]]; then
      [ -n "$old" ] || old=" $(awk 'NR > 1 && $2 != "queued" && $2 != "running" { printf "%s ", $1 }' <<< "$rows")"
      while read -r id st; do
        [ "$id" != read ] && [ -n "$id" ] || continue
        if [ "$st" = queued ] || [ "$st" = running ] || [ $((10#$id)) -gt $last ] || [[ "$old" != *" $id "* ]]; then echo "job $id $st"; return 0; fi
      done <<< "$rows"
    fi
    n=$((n + 1)); [ $n -lt 30 ] || break; sleep 60
  done
  return 1
}
# a failed job whose log the task read as a cut by time (its id on a line of <name>.cut) counts like exit 7: the chain goes on
cutjob() { grep -qx "$1" $D/$N.cut 2>/dev/null; }
declare -A TRY=([m025]=0 [v1t]=0 [hf]=0 [lx]=0)
pick() {
  local L
  L=$(cat $D/$N.prefer 2>/dev/null || true)
  [ -n "$L" ] && [ "$(clips $L)" -lt 3 ] && [ ${TRY[$L]} -lt 2 ] && { echo $L; return; }
  for L in m025 v1t; do [ "$(clips $L)" = 0 ] && [ ${TRY[$L]} -lt 3 ] && { echo $L; return; }; done
  for L in m025 v1t hf lx; do [ "$(clips $L)" -lt 2 ] && [ ${TRY[$L]} -lt 2 ] && { echo $L; return; }; done
  for L in m025 v1t hf lx; do [ "$(clips $L)" -lt 3 ] && [ ${TRY[$L]} -lt 3 ] && { echo $L; return; }; done
  true
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
turn=0
while [ $turn -lt 16 ]; do
  turn=$((turn + 1))
  LABEL=$(pick); [ -n "$LABEL" ] || { say "every arm has its clips or its tries"; break; }
  TRY[$LABEL]=$((${TRY[$LABEL]} + 1)); t=${TRY[$LABEL]}; key=$LABEL.$t; spec=$D/spec-$LABEL.txt; O=$R/out/${SHA:0:12}-$LABEL
  replay=0; grep -qP "^\Q$key\E\tend\t" "$CHAIN_STATE" 2>/dev/null && replay=1
  known=0; grep -qP "^\Q$key\E\t(job|end)\t" "$CHAIN_STATE" 2>/dev/null && known=1
  if [ $known = 0 ]; then
    [ "$(started)" -lt $CAP ] || { say "job cap reached ($CAP started): $LABEL has $(clips $LABEL) of 3 clips, no further job"; break; }
    if grep -q . "$CHAIN_STATE" 2>/dev/null; then
      if [ "${NOGATE:-0}" = 1 ]; then say "$key: submitting at once (the 19:45 PST update: 'submit it at this wake'; task #1109 is done and has no job in blx04's queue)"
      elif seen=$(gate); then say "$key: a task #1109 job is in blx04's queue or ran ($seen): submitting"
      else
        say "$key: no task #1109 job on blx04 in the 30 minutes after our last job ended: submitting"
        ttp note "t1108: no job of task #1109 appeared in blx04's queue in the 30 minutes after our last job ended ($(now)); submitting $(cell $LABEL) job $key now, as the 15:55 PST update says." >> $D/$N.log 2>&1 || true
      fi
    fi
    bash $D/run1108.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$key input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; break; }
    ttp obligation progress o379 "t1108 (repainted background, tt-metal main ${SHA:0:12}): submitting blx04 job $key, job $(( $(started) + 1 )) of at most $CAP ($(clips m025)/$(clips v1t)/$(clips hf)/$(clips lx) of 3 clips for Mystic/Turbo/HyperFlow/LightX2V) $(now); rule written first: /home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/RULE.txt" >> $D/$N.log 2>&1 || true
  fi
  before=$(clips $LABEL)
  rc=0; chain_job $key $D/blx04-submit.sh $spec < /dev/null || rc=$?
  L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
    TRY[$LABEL]=$((t - 1)); [ $replay = 1 ] && { TRY[$LABEL]=$t; continue; }
    hold=$(running_id); n=0
    say "$key job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
    mv "$CHAIN_STATE" "$CHAIN_STATE.tmp" && grep -vP "^\Q$key\E\t" "$CHAIN_STATE.tmp" > "$CHAIN_STATE" || true; rm -f "$CHAIN_STATE.tmp"
    while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
    continue
  fi
  if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$key job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
  [ -n "$CHAIN_JOB_ID" ] || { say "$key no job (rc=$rc)"; FAIL=12; break; }
  grep -qx "$CHAIN_JOB_ID" $JOBS || echo "$CHAIN_JOB_ID" >> $JOBS
  after=$(clips $LABEL)
  if [ $replay = 0 ]; then
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 60)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t1108-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; exit 0
    fi
    say "$key job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$after stopped=$(cat $O/stopped 2>/dev/null | cut -c1-90) times=$(cat $O/times.json 2>/dev/null | tr -d '\n') load=$(tail -1 $O/setup.jsonl 2>/dev/null | grep -oE '"load_s": [0-9.]+' | head -1) started=$(started)/$CAP box=blx04"
    ttp note "t1108 blx04 job $CHAIN_JOB_ID ($(cell $LABEL), tt-metal main ${SHA:0:12}, try $t) ended $(now): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS, $after of 3 clips on disk ($before before); $(started) of at most $CAP jobs started. $([ "$after" -gt "$before" ] && echo 'Export, measure and strips follow on the CPU.' || echo "No new clip: $(cat $O/stopped 2>/dev/null | cut -c1-120)")" >> $D/$N.log 2>&1 || true
    if [ "$CHAIN_JOB_EXIT" = 0 ] || [ "$CHAIN_JOB_EXIT" = 7 ]; then
      ttp progress report result --key t1108-$key "blx04 job $CHAIN_JOB_ID ($LABEL from main ${SHA:0:12}): exit=$CHAIN_JOB_EXIT clips=$after of 3" >> $D/$N.log 2>&1 || true
    fi
  fi
  have=$(posted $LABEL); [ "$after" -gt "${have:-0}" ] && post $LABEL &
  [ "$CHAIN_JOB_EXIT" = 0 ] || [ "$CHAIN_JOB_EXIT" = 7 ] || cutjob "$CHAIN_JOB_ID" && continue
  if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
    [ $replay = 1 ] || sleep 120  # a user's job took the box (users go first): the next try waits its turn and resumes
    continue
  fi
  FAIL=1; say "$key failed: exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS; chain stopped, $(started) of $CAP jobs started"
  ttp progress report failure --key t1108-$LABEL "blx04 job $CHAIN_JOB_ID ($LABEL from main ${SHA:0:12}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS" >> $D/$N.log 2>&1 || true
  ttp note "result: $(cell $LABEL): blx04 job $CHAIN_JOB_ID failed (exit=$CHAIN_JOB_EXIT, $CHAIN_JOB_STATUS) $(now), $after of 3 clips on disk; the chain stopped so the cause is read before another job is spent. Log: $O/batch/run.last.log" >> $D/$N.log 2>&1 || true
  break
done
wait
say "chain done fail=$FAIL started=$(started)/$CAP clips m025=$(clips m025) v1t=$(clips v1t) hf=$(clips hf) lx=$(clips lx)"
