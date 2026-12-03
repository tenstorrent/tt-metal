#!/bin/bash
# chain1186b.sh
# Task #1186, step 3 on blx04's broker, after chain1186.sh ended with the main clip kept: ONE job,
# runo1186.sh <today's ltx-rt head> <seconds>: our leg re-rendered on today's head with every change of ours off,
# from job 226's start noise (label s3hf.d2). It reads the transformer leaf tt-metal main wrote in step 2 through a
# link in this task's own cache folder and converts nothing (the driver stops on a cache miss). Gates before the
# submit: the main clip is kept; under 4 jobs in the task; box time left of the task's 35 minutes; main's leaf has
# the file names and tensor sizes of the leaf today's head already loads (task #1165's base H3 + HyperFlow leaf).
# A gate that refuses, or a failed job, ends step 3 without a retry: job 226's clip then stays the leg.
# After that the pair's read (read1186.sh, CPU) runs whenever the main clip exists. End marker s3hfd2.done.
# Launch: ttp detach chain1186b --idle-ok "waits on the blx04 broker" -- bash chain1186b.sh
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1186; P=/home/smarton/fasth3/tt-metal/tt-project
N=s3hfd2; LABEL=s3hf.d2; CAP=4; BOX_S=2100; CLIP=s3hf-ex4s-10-f8-d2-s44
SHA=b6a77fd244e658b1e9f53b40cd31b5b95cfa887f; RUN=runo1186.sh
O=/home/smarton/fasth3/private/sulphur3/hf8-main
T=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0
MAINLEAF=$R/dit_cache-main-s3hf/minimax-h3/$T
LINK=$R/dit_cache-ours-s3hf/minimax-h3/$T
REFLEAF=/home/smarton/fasth3/data/t1165/dit_cache/minimax-h3/$T/TP4_0_SP8_1_mesh4x8_bf16
MAINREC=$R/out/s3hf.e/s3hf-ex4s-10-f8-e-s44.json
export FH_URGENT_TASK=t1186
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
OUTD=$R/out/$LABEL
ids() { sort -u $D/s3hfe.ran $D/$N.ran 2>/dev/null | grep -E '^[0-9]+$' || true; }
used_s() {  # box seconds of the task's jobs so far; a job whose runtime cannot be read counts as 600
  local s=0 id r
  for id in $(ids); do
    r=$(tt-device-mcp status -j "$id" 2>/dev/null | awk '/^Runtime:/ { sub(/s$/, "", $2); print int($2 + 0.999); exit }')
    s=$((s + ${r:-600}))
  done
  echo $s
}
read_pair() {  # the pair's read (CPU), with or without the re-render
  [ -s $O/s3hf-ex4s-10-f8-e-s44.mp4 ] || { say "no main clip: no read"; return 0; }
  bash $D/read1186.sh >> $D/$N.read.log 2>&1 || say "read1186.sh rc=$? (see $N.read.log)"
  say "read: $(tail -1 $D/$N.read.log)"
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
submit() {  # the submit script, and a note the moment the broker has the job
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "task #1186 $N: blx04 job $id (Sulphur 3 folder copy + HyperFlow 8 forwards at 1344x768 on today's ltx-rt head ${SHA:0:12}, every change of ours off, the weights main converted) submitted $(now), place $(place "$id") in line, preemptable" >> $D/$N.log 2>&1 || true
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
  ttp notify --severity low "Sulphur 3 + HyperFlow clip on today's ltx-rt head (${SHA:0:12}) with every change of ours off, re-rendered on blx04 job ${CHAIN_JOB_ID:-?} from job 226's start noise, exported $(now): $c (the hedgehog start frame, 10 s 1344x768, 8 forwards, seed 44; it reads the weights tt-metal main converted). Its job record is its row in $O/index.jsonl. Nobody has looked at it yet; the read of the banner beside the tt-metal main clip follows." >> $D/$N.log 2>&1 || true
  ttp note "task #1186 clip: $c (Sulphur 3 folder copy + HyperFlow 8 on today's ltx-rt head, our changes off, blx04 job ${CHAIN_JOB_ID:-?}), exported $(now)" >> $D/$N.log 2>&1 || true
}
mkdir -p $R/sent $R/tmp
# 1. chain a's end (it waits in blx04's line; up to 12 h)
n=0; until [ -e $D/s3hfe.done ]; do
  n=$((n + 1)); [ $n -le 720 ] || { say "chain a did not end in 12 h: nothing submitted"; FAIL=20; exit 0; }
  sleep 60; done
sleep 5
if [ ! -e $MAINREC ]; then
  say "chain a ended (rc $(cat $D/s3hfe.done)) without the main clip: no re-render"; FAIL=21; read_pair; exit 0
fi
k=$(cut -f1 $CHAIN_STATE 2>/dev/null | grep -E "^$N\.[0-9]+$" | sort -u | grep -c . || true); k=${k:-0}
# a key a stop left without its end is taken up again by chain_job, not submitted twice
case "$(tail -1 $CHAIN_STATE 2>/dev/null | cut -f2)" in job | pending) k=$((k - 1)) ;; esac
own() { sort -u $D/$N.ran 2>/dev/null | grep -c . || true; }
while :; do  # 'break' ends step 3, the read follows; a second pass only after a preempt, a kill or the time guard
  [ ! -e $OUTD/$CLIP.json ] || { post; say "the clip is kept already: nothing submitted"; break; }
  [ "$(own)" -lt 2 ] || { say "step 3 has run its jobs ($(sort -u $D/$N.ran | tr '\n' ' ')): no more"; FAIL=22; break; }
  [ "$(ids | grep -c . || true)" -lt "$CAP" ] || { say "job cap $CAP of the task reached: no re-render"; FAIL=17; break; }
  used=$(used_s); BUD=$((BOX_S - used - 30)); [ $BUD -le 570 ] || BUD=570
  [ $BUD -ge 330 ] || { say "box time used $used s of $BOX_S: $BUD s left is under the 330 s a re-render needs: no re-render"; FAIL=23; break; }
  # main's leaf against the leaf today's head already loads: same file names, same tensor sizes
  [ -f $MAINLEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ] || { say "main's leaf has no marker: no re-render"; FAIL=24; break; }
  a=$(cd $MAINLEAF/TP4_0_SP8_1_mesh4x8_bf16 && find . -type f ! -name cache_dict.json -printf '%P %s\n' | sort | sha256sum | cut -c1-16)
  b=$(cd $REFLEAF && find . -type f ! -name cache_dict.json -printf '%P %s\n' | sort | sha256sum | cut -c1-16)
  na=$(find $MAINLEAF/TP4_0_SP8_1_mesh4x8_bf16 -type f | grep -c . || true)
  [ "$a" = "$b" ] && [ "$na" = 535 ] || { say "main's leaf ($na files, names and sizes $a) is not laid out as the leaf today's head loads ($b): no re-render"; FAIL=25; break; }
  ln -sfn $MAINLEAF $LINK
  bash $D/$RUN "$SHA" check >> $D/$N.log 2>&1 || { say "input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; break; }
  n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
    n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; break 2; }
    sleep 120; done
  spec=$D/spec-$N.txt
  printf 'ID=t1186-%s\nTASK=t1186\nCONFIG=t1186-s3hf\nTIMEOUT=%s\nWORKDIR=%s\nENV=%s\nCMD=bash %s/%s %s %s\n' \
    $N $((BUD + 30)) $R $P/t636/env636.yaml $D $RUN "$SHA" $BUD > $spec.tmp && mv $spec.tmp $spec
  say "gates passed: box time used $used s, budget $BUD s, leaf layout $a ($na files)"
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
  while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
    t=$((t + 1)); k=$((k + 1))
    rc=0; chain_job $N.$k submit $spec < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      say "$N.$k job=$CHAIN_JOB_ID cancelled in the queue (no try)"; sleep 300; continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$N.$k job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    started=1; break
  done
  [ $started = 1 ] || { say "$N: no job started in $t submits"; FAIL=12; break; }
  [ -n "$CHAIN_JOB_ID" ] || { say "$N.$k: no job id (rc=$rc): chain stops"; FAIL=12; break; }
  echo "$CHAIN_JOB_ID" >> $D/$N.ran
  if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
    say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
    FAIL=99; post; break
  fi
  why=; [ ! -s $OUTD/stopped ] || why=" ($(head -c 300 $OUTD/stopped | tr '\n' ' '))"
  kept=$(ls $OUTD/*.json 2>/dev/null | grep -c . || true)
  say "$N.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $kept clips kept under $LABEL$why"
  ttp note "task #1186 $N: blx04 job $CHAIN_JOB_ID (Sulphur 3 + HyperFlow 8 on today's ltx-rt head, our changes off) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $kept clips kept under $LABEL$why" >> $D/$N.log 2>&1 || true
  post
  ttp progress report result --key "$N.$k" "blx04 job $CHAIN_JOB_ID ($LABEL) exit $CHAIN_JOB_EXIT: $kept clips kept; under $O" >> $D/$N.log 2>&1 || true
  [ "$CHAIN_JOB_EXIT" != 0 ] || break
  if [ "$CHAIN_JOB_EXIT" = 7 ] || [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
    say "job $CHAIN_JOB_ID ended by the time guard, a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): one more job if the caps allow"
    sleep 120  # users go first: the next job waits its turn
    continue
  fi
  FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: no retry, job 226's clip stays the leg"
  break
done
read_pair
say "chain b done fail=$FAIL jobs of the task=$(ids | grep -c . || true)"
