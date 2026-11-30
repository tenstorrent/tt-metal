#!/bin/bash
# t1037 chain (from t1036's chain1036.sh): the card workflow's two-pass on blx04 without holding the device for the
# host's upscale. Three steps, each resumed from what is on disk:
#   1. blx04 broker job `small` (run1037.sh): the first passes of seeds 6, 15, 7 at 896x512, their latents saved;
#   2. the learned latent upscaler on the host CPU (upscale1037.py through fasth3-cpu: one process, 4 threads,
#      cores 16-23), one seed after another, 32x56 -> 48x84 latents;
#   3. blx04 broker job `full`: the second passes at 1344x768 from the upscaled latents, exported with sound.
# Then post1037.py numbers (CPU: copies the clips to the result folder, shimmer, times, crops of the regions
# written before any crop was opened).
#   chain1037.sh <commit>   launched with: ttp detach --idle-ok "waits on the blx04 broker" chain1037 -- ...
# Before every submit: run1037.sh's input checks on the host (they also restore a broken weight cache link). The
# single-pass sweep's jobs (task 1036) go ahead of ours when both wait: while its chain is between jobs, ours
# waits for its submit and then queues behind it. A job is resubmitted only when it ended with exit 7 (out of time,
# or a user's job took the box). Results: chain1037.results (one line a step, PST); chain1037.done holds the exit
# code when the chain ends.
# Rerun of 2026-11-30: the first full job (580, key full.1) ran from upscaled latents made without the node's mean/std
# step (upscale1037.py's old default): void, moved to <out>/void-asis/. The small job (573) stands and is not run
# again; the upscale runs in the node's space and its own check must pass; the full job's key is full-node.<try>.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1037; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?commit}; N=chain1037
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
WEIGHTS=$R/dl-weights/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors
WSHA=6e0f35692784ba2376704a48a90fb07f90aef76ef21200d5525d6627a54fe909
NODE=$R/dl-node/x/Comfyui_Minimax_h3_latent_Upscaler-main/nodes/minimax_h3_latent_upscaler_2d.py  # read as text only
VAECFG=/home/smarton/models/minimax-h3/vae/config.json
export FH_URGENT_TASK=t1037
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=2
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
prog() { ttp obligation progress o278 "t1037 real two-pass: $* $(now); rows: $D/$N.results" >> $D/$N.log 2>&1 || true; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
# Task 1036's jobs go ahead of ours when both wait (spec): its chain between two jobs (its CPU step) is about to
# submit, so ours waits for that job to be in the broker and then queues behind it. Its chain ended, not running
# (a reboot took it and nothing relaunched it yet) or without a job for 20 minutes: ours goes.
yield_1036() {
  local n=0
  while [ $n -lt 20 ]; do
    bash $P/t1036/wait1036.sh all > /dev/null 2>&1 && return 0
    grep -qsa "t1036/chain1036[.]sh" /proc/[0-9]*/cmdline || return 0  # read only: is its chain alive
    tt-device-mcp status 2>/dev/null | awk '/^RECENT/ { exit } /t1036\/run1036/ { f = 1 } END { exit !f }' && return 0
    n=$((n + 1)); sleep 60
  done
  return 0
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
O=$R/out/${SHA:0:12}
for LABEL in small full; do
  KEY=$LABEL
  if [ $LABEL = small ] && [ -e $O/done-small ] && [ -s $O/s6-small.safetensors ] && [ -s $O/s15-small.safetensors ] \
    && [ -s $O/s7-small.safetensors ]; then continue; fi  # job 573's latents stand
  if [ $LABEL = full ]; then
    KEY=full-node
    # the host's learned upscale, the device not held: one seed after another, a seed already upscaled is skipped
    echo "$WSHA  $WEIGHTS" | sha256sum -c --status || { say "upscale: the weights file does not have sha256 $WSHA: nothing run"; FAIL=15; exit 0; }
    for k in s6 s15 s7; do
      [ -s $O/$k-up.safetensors ] && grep -qs "\"key\": \"$k\".*\"space\": \"node\".*\"sane\": true" $O/upscale.jsonl && continue
      [ -s $O/$k-small.safetensors ] || { say "upscale $k: no small latent at $O/$k-small.safetensors"; FAIL=14; exit 0; }
      t0=$(date +%s)
      rm -f "${O:?}/${k:?}-up.safetensors"
      $P/harness/bin/fasth3-cpu $PY -I $D/upscale1037.py --model-py $D/h3up_model.py --weights $WEIGHTS \
        --space node --node-py $NODE --vae-config $VAECFG \
        --in $O/$k-small.safetensors --target 48 84 --out $O/$k-up.safetensors > $O/up-$k.log 2>&1 || true
      line=$(sed -n 's/^UPSCALE1037 //p' $O/up-$k.log 2>/dev/null | tail -1) || true
      if [ -s $O/$k-up.safetensors ] && echo "$line" | grep -q '"ok": true' && echo "$line" | grep -q '"space": "node".*"sane": true'; then
        echo "{\"key\": \"$k\", \"wall_s\": $(($(date +%s) - t0)), ${line#\{}" >> $O/upscale.jsonl
        say "upscale $k: $(echo "$line" | grep -oE '"(in|out|scale|upscale_s|space|corr_vs_trilinear_mean|std_ratio_vs_trilinear|in_std|out_std|rms_vs_trilinear)": ("[a-z-]*"|[^"]*)' | tr -d '"' | tr '\n' ' ')"
        prog "host upscale of $k done ($O/$k-up.safetensors)"
      else
        rm -f "${O:?}/${k:?}-up.safetensors"
        say "upscale $k failed or not a valid latent (space check): $(echo "$line" | grep -oE '"(ok|sane|corr_vs_trilinear_mean|std_ratio_vs_trilinear|out_std)": [^,]*' | tr -d '"' | tr '\n' ' ') $(tail -1 $O/up-$k.log | cut -c1-120)"; FAIL=16; exit 0
      fi
    done
  fi
  spec=$D/spec-$LABEL.txt
  printf 'ID=t1037-%s\nTASK=t1037\nCONFIG=t1037-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1037.sh %s %s\n' \
    $LABEL $LABEL $R $P/t636/env636.yaml $D "$SHA" $LABEL > $spec
  ran=0; t=0; CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=
  while [ $ran -lt 4 ] && [ $t -lt 30 ]; do
    t=$((t + 1))
    bash $D/run1037.sh "$SHA" $LABEL check >> $D/$N.log 2>&1 || { say "$KEY.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; exit 0; }
    if ! grep -q "^$KEY.$t	" "$CHAIN_STATE" 2>/dev/null; then
      yield_1036
      prog "submitting blx04 job $KEY.$t"
    fi
    rc=0; chain_job $KEY.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id) || true; n=0
      say "$KEY.$t job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$KEY.$t job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    [ -n "$CHAIN_JOB_ID" ] || { say "$KEY.$t no job (rc=$rc): every submission was refused or the submit's outcome is unknown"; break; }
    ran=$((ran + 1))
    if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t1037-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; exit 0
    fi
    say "$KEY.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc files=$(ls $O/*-small.safetensors $O/*-real.mp4 $O/s6-small.mp4 2>/dev/null | wc -l) box=blx04 $(tail -3 $O/batch-$LABEL/run.log 2>/dev/null | grep -m1 '^\[t1037\] rc=' | cut -c1-160)"
    prog "blx04 job $CHAIN_JOB_ID ($LABEL) ended exit=$CHAIN_JOB_EXIT"
    [ "$CHAIN_JOB_EXIT" = 0 ] && break
    [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ] || break
    [ "$CHAIN_JOB_EXIT" = 7 ] || sleep 120  # a user's job took the box (users go first): the next try waits its turn and resumes
  done
  k=failure; [ "$CHAIN_JOB_EXIT" = 0 ] && k=result
  ttp progress report $k --key t1037-$LABEL "blx04 job $CHAIN_JOB_ID ($LABEL pass of the card two-pass at ${SHA:0:12}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS" || true
  echo "$LABEL exit=${CHAIN_JOB_EXIT:-none}" >> $D/$N.labels
  # the full pass needs the small pass: a failed label ends the chain
  [ "$CHAIN_JOB_EXIT" = 0 ] || { FAIL=1; say "$LABEL ended ${CHAIN_JOB_EXIT:-unsubmitted} after $ran jobs: chain stops"; exit 0; }
done
# the numbers of the finished clips (CPU, one process, 4 threads, no job of ours beside it)
if [ -r $D/post1037.py ]; then
  rows=$($P/harness/bin/fasth3-cpu $PY $D/post1037.py numbers 2>> $D/$N.log | tee -a $D/$N.log | sed -n 's/^ROWS: //p' | tail -1) || true
  say "post rows: ${rows:-none (post failed: see $N.log)}"
  prog "both jobs ended, numbers measured: ${rows:-none}"
else
  say "post1037.py not there: numbers not measured"
fi
say "chain done fail=$FAIL"
