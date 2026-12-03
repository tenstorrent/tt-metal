#!/bin/bash
# chain1186.sh [<max jobs, default 3>]
# Task #1186, step 2 on blx04's broker: runm1186.sh <main commit> 570 (600 s, preemptable): Sulphur 3's folder copy +
# HyperFlow at 8 forwards, 1344x768, on tt-metal main, one clip. The task has at most 4 jobs in all: 3 here (the leaf
# job, the render, one spare), so one is left for the re-render of our leg if step 3 needs it. The first job converts the transformer and writes it as our own
# leaf; if it ran out of time before the clip (exit 7), or a preempt or a kill ended it, one more job renders from
# the leaf. A job cancelled or expired in the queue never started and is no try. After each job post1186.py exports
# the kept clip (x264 veryfast crf 17) into the result folder and the clip is sent by notify with its path.
# From tt-project/t1177/chain1177.sh.
# Launch: ttp detach chain1186 --idle-ok "waits on the blx04 broker" -- bash chain1186.sh
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1186; P=/home/smarton/fasth3/tt-metal/tt-project
N=s3hfe; LABEL=s3hf.e; MAXJOBS=${1:-3}; CAP=4; CLIP=s3hf-ex4s-10-f8-e-s44
SHA=ef845e9eb28a370e7f7c19f3cba6dd46803dddc5; RUN=runm1186.sh
O=/home/smarton/fasth3/private/sulphur3/hf8-main
export FH_URGENT_TASK=t1186
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
OUTD=$R/out/$LABEL
state() { echo "$(ls $OUTD/*.json 2>/dev/null | grep -c . || true) clips kept under $LABEL, own transformer leaf $(ls -d $R/dit_cache-main-s3hf/minimax-h3/transformer* 2>/dev/null | grep -c . || true)"; }
ran() { sort -u $D/$N.ran 2>/dev/null | grep -c . || true; }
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
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "task #1186 $N: blx04 job $id (Sulphur 3 folder copy + HyperFlow 8 forwards at 1344x768 on tt-metal main ${SHA:0:12}) submitted $(now), place $(place "$id") in line, 600 s preemptable" >> $D/$N.log 2>&1 || true
  return $rc
}
post() {  # export of the kept clip (CPU; through fasth3-cpu), then one notify for a new clip
  local c b
  (cd $R/tmp && $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/post1186.py --export $LABEL) >> $D/$N.post.log 2>&1 || echo "post rc=$? $(now)" >> $D/$N.post.log
  c=$O/$CLIP.mp4
  [ -e "$c" ] || return 0
  b=$(basename $c .mp4)
  [ ! -e $R/sent/$b ] || return 0
  : > $R/sent/$b
  ttp notify --severity low "Sulphur 3 + HyperFlow clip on tt-metal main, rendered on blx04 job ${CHAIN_JOB_ID:-?} (main ${SHA:0:12}: Sulphur 3's folder copy, nothing of our tree), exported $(now): $c (the hedgehog start frame, 10 s 1344x768, 8 forwards, seed 44, the start noise of job 226). Its job record is its row in $O/index.jsonl. Nobody has looked at it yet; the read of the banner beside job 226's clip follows." >> $D/$N.log 2>&1 || true
  ttp note "task #1186 clip: $c (Sulphur 3 folder copy + HyperFlow 8 on tt-metal main, blx04 job ${CHAIN_JOB_ID:-?}), exported $(now)" >> $D/$N.log 2>&1 || true
}
mkdir -p $R/sent $R/tmp
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
k=$(cut -f1 $CHAIN_STATE 2>/dev/null | grep -E "^$N\.[0-9]+$" | sort -u | grep -c . || true); k=${k:-0}
# a key a stop left without its end is taken up again by chain_job, not submitted twice
case "$(tail -1 $CHAIN_STATE 2>/dev/null | cut -f2)" in job | pending) k=$((k - 1)) ;; esac
spec=$D/spec-$N.txt
printf 'ID=t1186-%s\nTASK=t1186\nCONFIG=t1186-s3hf\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/%s %s 570\n' \
  $N $R $P/t636/env636.yaml $D $RUN "$SHA" > $spec.tmp && mv $spec.tmp $spec
while :; do
  [ ! -e $OUTD/$CLIP.json ] || { post; say "the clip is kept already: nothing submitted"; break; }
  [ "$(ran)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS of $N reached: $(state)"; FAIL=16; break; }
  [ "$(ran)" -lt "$CAP" ] || { say "job cap $CAP of the task reached: $(state)"; FAIL=17; break; }
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
  while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
    t=$((t + 1)); k=$((k + 1))
    bash $D/$RUN "$SHA" check >> $D/$N.log 2>&1 || { say "$N.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; exit 0; }
    rc=0; chain_job $N.$k submit $spec < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id); n=0
      say "$N.$k job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$N.$k job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    started=1; break
  done
  [ $started = 1 ] || { say "$N: no job started in $t submits"; FAIL=12; break; }
  [ -n "$CHAIN_JOB_ID" ] || { say "$N.$k: no job id (rc=$rc): chain stops"; FAIL=12; break; }
  new=1; grep -qx "$CHAIN_JOB_ID" $D/$N.ran 2>/dev/null && new=0
  echo "$CHAIN_JOB_ID" >> $D/$N.ran
  if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
    FAIL=99; post; exit 0
  fi
  why=; [ ! -s $OUTD/stopped ] || why=" ($(head -c 300 $OUTD/stopped | tr '\n' ' '))"
  if [ $new = 1 ]; then
    say "$N.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)$why"
    ttp note "task #1186 $N: blx04 job $CHAIN_JOB_ID (Sulphur 3 + HyperFlow 8 on main) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $D/$N.log 2>&1 || true
  fi
  post
  ttp progress report result --key "$N.$k" "blx04 job $CHAIN_JOB_ID ($LABEL) exit $CHAIN_JOB_EXIT: $(state); kept under $O" >> $D/$N.log 2>&1 || true
  [ "$CHAIN_JOB_EXIT" != 0 ] || break
  if [ "$CHAIN_JOB_EXIT" = 7 ]; then say "job $CHAIN_JOB_ID ran out of time before the clip: one more job renders from the leaf if a job is left"; continue; fi
  if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
    say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): retried once if a job is left"
    sleep 120  # users go first: the next job waits its turn
    continue
  fi
  FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops, no retry"; break
done
say "chain done fail=$FAIL jobs=$(ran): $(state)"
