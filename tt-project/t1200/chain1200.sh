#!/bin/bash
# chain1200.sh
# Task #1200, chain A on blx04's broker (one job at a time, each behind every job already in line, preemptable,
# at most 600 s, one model load a job). Sulphur 3's folder copy + HyperFlow at 8 forwards, case ex4, 1344x768, 10 s.
#   1. /home has 380 G free (waits up to 12 h), then Sulphur 3's transformer files are read once into the page cache.
#   2. leaf job: tt-metal main converts the transformer into this task's own leaf (runm1200.sh <main> <s> leaf), no clip.
#      After it: the leaf has the file names and tensor sizes of the leaf today's head loads; our tree then reads it
#      through a link.
#   3. like-main job: today's ltx-rt head set like main wherever a switch exists (runo1200.sh <head> <s> lm), from
#      job 226's start noise. Its clip is exported and its banner numbers read (banner1200.py, CPU).
#   4. Only if both banner windows keep pcc >= 0.9 from frame 60 to the last frame: the three flips f1 (dynamic
#      length), f2 (attention matmul mode), f3 (matmul fidelities), one job each. Else none: a first-forward compare
#      needs drivers a model run writes.
#   5. Second seed (42), if the caps leave room for what is still to come: main (e42), then ours with every
#      change off (d42).
# A step gets at most 2 jobs, the second only after the time guard, a preempt or a kill: a job that fails twice
# for the same reason gets no third try. A failed flip does not stop the next one; the end marker then holds the
# last failure's code and s3hfc.results has each step. Caps of the task: 10 jobs, 90 box-minutes. The verdicts by RULE.txt
# (crops, difference sheets) are a model run's; this driver only renders, exports and measures.
# End marker s3hfc.done. Rerunning adopts recorded jobs (chainlib).
# Launch: ttp detach chain1200 --idle-ok "waits on the blx04 broker" -- bash chain1200.sh
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1200; P=/home/smarton/fasth3/tt-metal/tt-project
N=s3hfc; CAP=10; BOX_S=5400
MAIN=ef845e9eb28a370e7f7c19f3cba6dd46803dddc5; OURS=51a4e808fa4cca47283d69986316456cc35e3467
O=/home/smarton/fasth3/private/sulphur3/hf8-cause
T=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0
MAINLEAF=$R/dit_cache-main-s3hf/minimax-h3/$T
LINK=$R/dit_cache-ours-s3hf/minimax-h3/$T
REFLEAF=/home/smarton/fasth3/data/t1165/dit_cache/minimax-h3/$T/TP4_0_SP8_1_mesh4x8_bf16
MARK=$MAINLEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
S3T=/home/smarton/models/sulphur-3/h3-layout/transformer
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export FH_URGENT_TASK=t1200 TTP_TASK_ID=${TTP_TASK_ID:-1200} PATH=$P/harness/bin:$PATH
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=7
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
post() {  # post <label> <clip name>: export of the kept clip and its banner numbers (CPU; through fasth3-cpu)
  local LABEL=$1 CLIP=$2
  (cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I $D/post1200.py --export $LABEL) >> $D/$N.post.log 2>&1 || echo "post $LABEL rc=$? $(now)" >> $D/$N.post.log
  [ -s $O/$CLIP.mp4 ] || { say "$LABEL: no exported clip $O/$CLIP.mp4"; return 1; }
  (cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I $D/banner1200.py $D/banner-$CLIP.json $O/$CLIP.mp4) >> $D/$N.post.log 2>&1 || { say "$LABEL: banner numbers failed (see $N.post.log)"; return 1; }
  say "$LABEL: clip $O/$CLIP.mp4, banner $(banner_line $D/banner-$CLIP.json)"
  ttp note "task #1200 clip: $O/$CLIP.mp4 (blx04 job ${CHAIN_JOB_ID:-?}), exported $(now); banner numbers $(banner_line $D/banner-$CLIP.json); nobody has looked at it yet" >> $D/$N.log 2>&1 || true
}
banner_line() {  # the two windows' lowest pcc against frame 60 and the frame from which it stays under 0.5
  $PY -I -c '
import json, sys
r = json.load(open(sys.argv[1]))[0]["windows"]
out = []
for w in sorted(r):
    x = r[w]
    out.append("%s lowest pcc %.3f at frame %s, under 0.5 for good from %s" % (w, x["min_pcc"], x["min_pcc_frame"], x["mid"]))
print("; ".join(out))' "$1" 2>/dev/null || echo unreadable
}
banner_branch() {  # stays (both windows >= 0.9 throughout) | changes (both windows have a mid) | undecided
  $PY -I -c '
import json, sys
r = json.load(open(sys.argv[1]))[0]["windows"]
w = list(r.values())
print("stays" if all(x["min_pcc"] >= 0.9 and x["mid"] is None for x in w) else "changes" if all(x["mid"] is not None for x in w) else "undecided")' "$1" 2>/dev/null || echo unreadable
}
mkdir -p $R/tmp
# 1. room for the leaf, then the weights in the page cache (the leaf job has little time to spare)
if [ ! -e $MARK ]; then
  n=0; until [ "$(free_g)" -ge 380 ]; do
    [ $n -gt 0 ] || say "/home has $(free_g) G free: the leaf job waits for 380 G"
    n=$((n + 1)); [ $n -le 144 ] || { say "/home under 380 G free for 12 h ($(free_g) G): no leaf job, nothing rendered"; FAIL=30; exit 0; }
    sleep 300; done
  say "/home has $(free_g) G free: the leaf job may go"
  (cd $R/tmp && $P/harness/bin/fasth3-cpu cat $S3T/*.safetensors > /dev/null) || say "page cache read rc=$?"
  say "Sulphur 3's transformer files read once"
fi
# 2. the leaf
rc=0; step leaf runm1200.sh $MAIN leaf $MARK "tt-metal main ${MAIN:0:12} converts Sulphur 3 + HyperFlow into this task's own weight leaf, no clip" || rc=$?
[ $rc = 0 ] || { say "no leaf (step rc $rc, fail $FAIL): nothing rendered"; exit 0; }
a=$(cd $MAINLEAF/TP4_0_SP8_1_mesh4x8_bf16 && find . -type f ! -name cache_dict.json -printf '%P %s\n' | sort | sha256sum | cut -c1-16)
b=$(cd $REFLEAF && find . -type f ! -name cache_dict.json -printf '%P %s\n' | sort | sha256sum | cut -c1-16)
na=$(find $MAINLEAF/TP4_0_SP8_1_mesh4x8_bf16 -type f | grep -c . || true)
[ "$a" = "$b" ] && [ "$na" = 535 ] || { say "main's leaf ($na files, names and sizes $a) is not laid out as the leaf today's head loads ($b): nothing rendered on our tree"; FAIL=25; exit 0; }
ln -sfn $MAINLEAF $LINK
say "leaf ok: $na files, names and sizes $a; /home $(free_g) G free"
# 3. like main
LM=s3hf-ex4s-10-f8-lm-s44
rc=0; step lm runo1200.sh $OURS lm $R/out/s3hf.lm/$LM.json "Sulphur 3 + HyperFlow 8 forwards at 1344x768 on today's ltx-rt head ${OURS:0:12} set like main wherever a switch exists, job 226's start noise" || rc=$?
[ $rc != 99 ] || exit 0
BR=none
if [ $rc = 0 ] && post s3hf.lm $LM; then BR=$(banner_branch $D/banner-$LM.json); fi
say "like-main: branch by the numbers '$BR' (the verdict by RULE.txt needs the crops and the difference sheet: a model run's)"
echo "$BR" > $D/$N.branch
# 4. the flips, only when the banner stays by the numbers
if [ "$BR" = stays ]; then
  for v in f1 f2 f3; do
    case $v in
      f1) w="dynamic length back to ours (off)" ;;
      f2) w="attention matmul mode back to ours (accurate)" ;;
      f3) w="matmul fidelities back to ours (HiFi4)" ;;
    esac
    rc=0; step $v runo1200.sh $OURS $v $R/out/s3hf.$v/s3hf-ex4s-10-f8-$v-s44.json "Sulphur 3 + HyperFlow 8 on today's ltx-rt head set like main except $w, job 226's start noise" || rc=$?
    [ $rc != 99 ] || exit 0
    [ $rc != 0 ] || post s3hf.$v s3hf-ex4s-10-f8-$v-s44 || true
  done
fi
# 5. second seed, if the caps leave room for what is still to come (the two twins at the authors' size and a spare;
#    without flips also a first-forward compare's jobs)
room=6; [ "$BR" = stays ] || room=4
used=$(used_s)
if [ "$BR" = none ]; then
  say "second seed: not run by this chain (no like-main clip)"
elif [ "$(njobs)" -gt $room ] || [ $((used + 2 * 330 + 3 * 400)) -gt $BOX_S ]; then
  say "second seed: left out by this chain ($(njobs) jobs so far, room for it up to $room; box time used $used s)"
else
  rc=0; step e42 runm1200.sh $MAIN e42 $R/out/s3hf.e42/s3hf-ex4s-10-f8-e-s42.json "Sulphur 3 + HyperFlow 8 at 1344x768 on tt-metal main ${MAIN:0:12}, seed 42" || rc=$?
  [ $rc != 99 ] || exit 0
  [ $rc != 0 ] || post s3hf.e42 s3hf-ex4s-10-f8-e-s42 || true
  if [ $rc = 0 ]; then
    rc=0; step d42 runo1200.sh $OURS d42 $R/out/s3hf.d42/s3hf-ex4s-10-f8-d42-s42.json "Sulphur 3 + HyperFlow 8 at 1344x768 on today's ltx-rt head ${OURS:0:12}, every change of ours off, seed 42" || rc=$?
    [ $rc != 99 ] || exit 0
    [ $rc != 0 ] || post s3hf.d42 s3hf-ex4s-10-f8-d42-s42 || true
  fi
fi
say "chain a done fail=$FAIL jobs of the task=$(njobs) box time $(used_s) s, /home $(free_g) G free"
