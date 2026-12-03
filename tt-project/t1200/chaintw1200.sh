#!/bin/bash
# t1200, the second chain. It starts its own work only after chain1200.sh (chain a) has ended, and counts that chain's
# jobs and box time with its own: at most 10 blx04 jobs and 5400 box seconds for the task. Never start chain a again
# while this one runs (chain a counts only its own jobs).
#   chaintw1200.sh <chain a's .rc path of ttp detach>
# 1. the first-forward compare, only when the like-main clip still changes by the numbers (s3hfc.branch = changes):
#    one job a tree (ffm tt-metal main, ffo ours set like main) at 1344x768 from job 226's start noise, the latents
#    after every forward kept; then cmp1200.py (main against ours).
# 2. the two device twins of the authors' CPU run (twm main, two ours with every switchable change off) at 448x256,
#    22 frames, from that run's start noise: they wait, without the device, for its noise-*.npy.
# 3. cmp1200.py once the authors' run has written DONE (or 6 h after the twins, with what is there).
# It deletes nothing: the weight leaf goes by a model run after the last render that needs it.
# Every job: one model load, 600 s at most, preemptable, behind every job in line, through blx04-submit.sh.
# The helpers from now() to step() are chain1200.sh's own lines 39-51 and 53-123, unchanged; ids() is redefined below.
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1200; P=/home/smarton/fasth3/tt-metal/tt-project
N=s3hft; A=s3hfc; CAP=10; BOX_S=5400; ARC=${1:-}
MAIN=ef845e9eb28a370e7f7c19f3cba6dd46803dddc5; OURS=51a4e808fa4cca47283d69986316456cc35e3467
O=/home/smarton/fasth3/private/sulphur3/hf8-cause
REF=$R/ref/ex4-s44-f22
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export FH_URGENT_TASK=t1200 TTP_TASK_ID=${TTP_TASK_ID:-1200} PATH=$P/harness/bin:$PATH
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=4
FAIL=0
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
free_g() { df -BG --output=avail /home | tail -1 | tr -dc 0-9; }
ids() { sort -u $D/$N.ran 2>/dev/null | grep -E '^[0-9]+$' || true; }
njobs() { ids | grep -c . || true; }
used_s() {  # box seconds of the task's jobs so far; a job whose runtime cannot be read counts as 600
  local s=0 id r
  for id in $(ids); do
    r=$(tt-device-mcp status -j "$id" 2>/dev/null | awk '/^Runtime:/ { sub(/s$/, "", $2); print int($2 + 0.999); exit }')
    s=$((s + ${r:-600}))
  done
  echo $s
}
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
place() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { print $1; f = 1; exit } END { if (!f) print "0 (running or ended)" }'; }
WHAT=
submit() {  # the submit script, and a note the moment the broker has the job
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "task #1200 $N: blx04 job $id ($WHAT) submitted $(now), place $(place "$id") in line, preemptable" >> $D/$N.log 2>&1 || true
  return $rc
}
# one step: step <key> <run script> <commit> <variant> <file that says the step is done> <what, for the notes>
# returns 0 with the done file there, 1 without it (FAIL says why), 99 after a device fault (the chain stops)
step() {
  local KEY=$1 RUN=$2 SHA=$3 VAR=$4 DONEF=$5 own=0 k=0 used BUD spec t rc L started ev n
  WHAT=$6
  while :; do
    [ ! -e "$DONEF" ] || { say "$KEY: kept ($DONEF)"; return 0; }
    [ $own -lt 2 ] || { say "$KEY: two jobs ran without the result: no third"; FAIL=22; return 1; }
    [ "$(njobs)" -lt "$CAP" ] || { say "$KEY: job cap $CAP of the task reached: not submitted"; FAIL=17; return 1; }
    used=$(used_s); BUD=$((BOX_S - used - 30)); [ $BUD -le 570 ] || BUD=570
    [ $BUD -ge 330 ] || { say "$KEY: box time used $used s of $BOX_S: $BUD s left is under the 330 s a job needs: not submitted"; FAIL=23; return 1; }
    bash $D/$RUN "$SHA" check $VAR >> $D/$N.log 2>&1 || { say "$KEY: input check failed (nothing submitted): $(tail -1 $D/$N.log | cut -c1-300)"; FAIL=13; return 1; }
    n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
      n=$((n + 1)); [ $n -le 240 ] || { say "$KEY: blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; return 1; }
      sleep 120; done
    n=0; until ttp occupancy blx04 --step test > /dev/null 2>&1; do  # a live stream on the box: stay off until it is over
      n=$((n + 1)); [ $n -le 240 ] || { say "$KEY: blx04 held by a live stream for 4 h: nothing submitted"; FAIL=11; return 1; }
      sleep 60; done
    spec=$D/spec-$N-$KEY.txt
    printf 'ID=t1200-%s\nTASK=t1200\nCONFIG=t1200-s3hf\nTIMEOUT=%s\nWORKDIR=%s\nENV=%s\nCMD=bash %s/%s %s %s %s\n' \
      $KEY $((BUD + 30)) $R $P/t636/env636.yaml $D $RUN "$SHA" $BUD $VAR > $spec.tmp && mv $spec.tmp $spec
    say "$KEY: gates passed: jobs so far $(njobs), box time used $used s, budget $BUD s"
    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
    while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
      t=$((t + 1)); k=$((k + 1))
      rc=0; chain_job $KEY.$k submit $spec < /dev/null || rc=$?
      L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
      if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
        say "$KEY.$k job=$CHAIN_JOB_ID cancelled in the queue (no try)"; sleep 300; continue
      fi
      if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$KEY.$k job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
      started=1; break
    done
    [ $started = 1 ] || { say "$KEY: no job started in $t submits"; FAIL=12; return 1; }
    [ -n "$CHAIN_JOB_ID" ] || { say "$KEY.$k: no job id (rc=$rc)"; FAIL=12; return 1; }
    echo "$CHAIN_JOB_ID" >> $D/$N.ran; own=$((own + 1))
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      say "$KEY: device fault after our job $CHAIN_JOB_ID: the chain stops, no retry"
      FAIL=99; return 99
    fi
    say "$KEY.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04 result $([ -e "$DONEF" ] && echo kept || echo none)"
    ttp note "task #1200 $N: blx04 job $CHAIN_JOB_ID ($WHAT) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS), result $([ -e "$DONEF" ] && echo kept || echo none)" >> $D/$N.log 2>&1 || true
    ttp progress report result --key "$N.$KEY.$k" "blx04 job $CHAIN_JOB_ID ($KEY) exit $CHAIN_JOB_EXIT: result $([ -e "$DONEF" ] && echo kept || echo none)" >> $D/$N.log 2>&1 || true
    [ ! -e "$DONEF" ] || continue
    if [ "$CHAIN_JOB_EXIT" = 7 ] || [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
      say "$KEY: job $CHAIN_JOB_ID ended by the time guard, a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): one more job if the caps allow"
      sleep 120  # others go first: the next job waits its turn
      continue
    fi
    FAIL=1; say "$KEY: job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: a failure, no retry"
    return 1
  done
}
# both chains' jobs count against the task's caps
ids() { sort -u $D/$A.ran $D/$N.ran 2>/dev/null | grep -E '^[0-9]+$' || true; }
compare() {  # the CPU compare of what is there (it waits its turn behind the task's other CPU step)
  local rc=0
  (cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I $D/cmp1200.py --out $O --ref $REF --twm $R/out/s3hf.twm --two $R/out/s3hf.two \
     --ffm $R/out/s3hf.ffm --ffo $R/out/s3hf.ffo) >> $D/$N.cmp.log 2>&1 || rc=$?
  say "compare ($1): cmp1200.py rc $rc; $(ls $O/authors-vs-device.txt $O/main-vs-ours-states-*.txt 2>/dev/null | tr '\n' ' ')"
  return $rc
}
mkdir -p $R/tmp $O
# 0. chain a first
n=0
while [ ! -e $D/$A.done ] && { [ -z "$ARC" ] || [ ! -e "$ARC" ]; }; do
  n=$((n + 1)); [ $n -le 1440 ] || { FAIL=31; say "chain a did not end within 24 h: nothing submitted"; exit 0; }
  sleep 60
done
[ ! -e $D/$A.safety_stop ] || { FAIL=99; say "chain a stopped on a device fault: nothing submitted"; exit 0; }
BR=$(cat $D/$A.branch 2>/dev/null); BR=${BR:-none}
say "chain a ended (its exit $(cat $D/$A.done 2>/dev/null)); like-main branch by the numbers '$BR'; jobs of the task so far $(njobs), box time $(used_s) s"
# 1. first-forward compare
if [ "$BR" = changes ]; then
  rc=0; step ffm runtw1200.sh $MAIN ffm $R/out/s3hf.ffm/s3hf-ex4s-10-f8-ffm-s44.json "first-forward compare: Sulphur 3 + HyperFlow 8 at 1344x768 on tt-metal main ${MAIN:0:12}, job 226's start noise, the latents after every forward kept" || rc=$?
  [ $rc != 99 ] || exit 0
  if [ $rc = 0 ]; then
    rc=0; step ffo runtw1200.sh $OURS ffo $R/out/s3hf.ffo/s3hf-ex4s-10-f8-ffo-s44.json "first-forward compare: the same on today's ltx-rt head ${OURS:0:12} set like main wherever a switch exists" || rc=$?
    [ $rc != 99 ] || exit 0
    [ $rc != 0 ] || compare "first forward, main against ours" || true
  fi
else
  say "first-forward compare: not run by this chain (branch '$BR': it is for a like-main clip that still changes)"
fi
# 2. the twins, once the authors' run has saved its start noise
n=0
while [ ! -e $REF/noise-video.npy ] || [ ! -e $REF/noise-audio.npy ]; do
  n=$((n + 1)); [ $n -le 1440 ] || break
  sleep 60
done
if [ ! -e $REF/noise-video.npy ] || [ ! -e $REF/noise-audio.npy ]; then
  FAIL=32; say "the authors' run has saved no start noise within 24 h: the twins are not run"; exit 0
fi
say "the authors' start noise is there ($REF)"
rc=0; step twm runtw1200.sh $MAIN twm $R/out/s3hf.twm/s3hf-ex4-f22-f8-twm-s44.json "device twin of the authors' CPU run: Sulphur 3 + HyperFlow 8 at 448x256, 22 frames, on tt-metal main ${MAIN:0:12}, the CPU run's start noise, the latents after every forward kept" || rc=$?
[ $rc != 99 ] || exit 0
rc=0; step two runtw1200.sh $OURS two $R/out/s3hf.two/s3hf-ex4-f22-f8-two-s44.json "device twin of the authors' CPU run: the same on today's ltx-rt head ${OURS:0:12}, every switchable change off" || rc=$?
[ $rc != 99 ] || exit 0
# 3. the compare against the authors' states
n=0
while [ ! -e $REF/DONE ]; do
  n=$((n + 1)); [ $n -le 360 ] || { say "the authors' run has no DONE 6 h after the twins: comparing what is there"; break; }
  sleep 60
done
compare "authors' states against the twins" || true
say "chain b done fail=$FAIL jobs of the task=$(njobs) box time $(used_s) s, /home $(free_g) G free"
