#!/bin/bash
# t1094 chain: at most 3 blx04 broker jobs of run1094.sh (600 s each, preemptable), one after another; a 4th only
# when the first alley two-pass clip measured clearly steadier (AMENDMENT.txt; coordinator update 06:07 PST 12-01).
#   job 1  first passes and one-pass controls (Mystic 0.25), hedgehog seed 42 first
#   job 2  (was job 894) first passes and controls after job 887's failed start
#   job 3  the moment the alley seed 6 first pass has an up- file (cpu1094.sh does the upscales): the second
#          passes whose up- file exists when the driver looks, the alley first
#   job 4  only with t1094/alley.verdict starting 'clearly steadier', once the other upscales ended: the rest
# The CPU worker (cpu1094.sh) makes the lossless copies, the exports, the upscales and the measures; this chain
# only submits and waits. Launch: ttp detach chain1094 --idle-ok "waits on the blx04 broker" -- bash chain1094.sh <commit>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1094; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; N=${2:-chain1094}; MAXJOBS=${3:-4}
[ "$MAXJOBS" -le 4 ] || { echo "max jobs $MAXJOBS over 4"; exit 2; }
export FH_URGENT_TASK=t1094
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
[ ! -s $D/$N.results ] || echo "relaunch $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
OM=$R/out/${SHA:0:12}-v1tm025; OT=$R/out/${SHA:0:12}-v1t
count() { ls $OM/$1 $OT/$1 2>/dev/null | grep -c . || true; }
state() { echo "first passes $(count 'p1-*.safetensors') upscaled $(count 'up-*.safetensors') clips $(count '*.ok')"; }
pending_up() { local n=0 f; for f in $OM/p1-*.safetensors $OT/p1-*.safetensors; do [ -e "$f" ] || continue; g=${f/\/p1-/\/up-}; [ -e "$g" ] || [ -e "$g.failed" ] || n=$((n + 1)); done; echo $n; }
ran_all() { sort -u $D/$N.ran 2>/dev/null | grep -c . || true; }
all_done() { [ -e $OM/done ] && [ -e $OT/done ]; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
LABEL=all
# a relaunch starts after the steps that already ended (job 887 ended on the driver's own assertion, fixed since)
t=$(grep -cE "^$LABEL\.[0-9]+[[:space:]]+end[[:space:]]" $CHAIN_STATE 2>/dev/null || true); t=${t:-0}
spec=$D/spec-$LABEL.txt
printf 'ID=t1094-%s\nTASK=t1094\nCONFIG=t1094-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1094.sh %s %s\n' \
  $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec.tmp && mv $spec.tmp $spec
while ! all_done; do
  j=$(ran_all)
  [ "$j" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS reached: $(state)"; break; }
  if [ "$j" -ge 2 ] && [ "$(count 'p1-*.safetensors')" -gt 0 ]; then
    n=0
    if [ "$j" = 2 ]; then  # job 3 goes the moment an alley upscale exists (it does not wait for the others), 4 h at most
      until [ -e $OM/up-046-fl-ca-s6.safetensors ] || [ -e $OM/up-030-fl-ca-s6.safetensors ] || [ $n -ge 960 ]; do n=$((n + 1)); sleep 15; done
      say "job 3 goes after $((n / 4)) min of waiting for the alley upscale: $(state)"
    else                   # job 4 only when the measured alley two-pass clip is clearly steadier, after the upscales left
      until [ -s $D/alley.verdict ] || [ $n -ge 120 ]; do n=$((n + 1)); sleep 60; done
      v=$(head -1 $D/alley.verdict 2>/dev/null || true)
      case "$v" in "clearly steadier"*) ;; *) say "no job 4: alley verdict is '${v:-not written after $n min}': $(state)"; break ;; esac
      until [ "$(pending_up)" = 0 ] || [ $n -ge 240 ]; do n=$((n + 1)); sleep 60; done
      say "job 4 goes (alley clip clearly steadier) after $n min: $(state)"
    fi
    [ "$(count 'up-*.safetensors')" -gt 0 ] || { say "no upscaled latent after the wait (is cpu1094 running?): chain stops"; FAIL=15; break; }
  fi
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0
  while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
    t=$((t + 1))
    bash $D/run1094.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$LABEL.$t input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; exit 0; }
    rc=0; chain_job $LABEL.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id); n=0
      say "$LABEL.$t job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$LABEL.$t job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    started=1; break
  done
  [ $started = 1 ] || { say "$LABEL: no job started in $t submits"; FAIL=12; break; }
  [ -n "$CHAIN_JOB_ID" ] || { say "$LABEL.$t: no job id (rc=$rc): chain stops"; FAIL=12; break; }
  new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.ran 2>/dev/null && new=0
  echo "$CHAIN_JOB_ID" >> $D/$N.ran
  if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
    ttp progress report failure --key t1094-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; exit 0
  fi
  if [ $new = 1 ]; then
    say "$LABEL.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)"
    ttp note "task 1094 two-pass: blx04 job $CHAIN_JOB_ID (job $(ran_all) of at most 3; a 4th only if the alley clip is clearly steadier) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state). Mystic marker: $(cd $OM 2>/dev/null && cat done idle stopped 2>/dev/null | head -1 | cut -c1-160)" >> $D/$N.log 2>&1 || true
    k=failure; { [ "$CHAIN_JOB_EXIT" = 0 ] || [ "$CHAIN_JOB_EXIT" = 7 ]; } && k=result
    ttp progress report $k --key t1094-$LABEL-$t "blx04 job $CHAIN_JOB_ID: exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS $(state)" >> $D/$N.log 2>&1 || true
  fi
  [ "$CHAIN_JOB_EXIT" = 0 ] && continue
  if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ]; then
    [ "$CHAIN_JOB_EXIT" = 7 ] || sleep 120  # a user's job took the box (users go first): the next job waits its turn
    continue
  fi
  FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops"; break
done
say "chain done fail=$FAIL jobs=$(ran_all): $(state)"
