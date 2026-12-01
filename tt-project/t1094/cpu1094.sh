#!/bin/bash
# t1094 CPU worker: everything of this task that runs on blx04's CPUs, as ONE process tree under fasth3-cpu
# (4 threads, nice 19, cores 16-23; one process at a time a task):
#   ttp detach cpu1094 --idle-ok "waits on device jobs" -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1094/cpu1094.sh
# It starts the fp32 reference (ref1094.sh) as its own child and, about every 30 s, looks for work of the device
# path: lossless copies and exports of new clips, the learned upscale of a first pass, the measures. While such a
# step runs the reference is paused (SIGSTOP to the process group this script started, SIGCONT after), so at most
# 4 threads of ours are busy. It ends when the chain has ended, nothing is left and the reference has ended.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1094; D=$P/t1094
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; S12=ad0eadcc6592
UPW=/home/smarton/fasth3/data/t1037/dl-weights/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors
L=$D/cpu1094.status; X=$R/ref
mkdir -p $X $R/exports $R/tmp
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M PST') $*" >> $L; }
REF=
if [ ! -e $X/done ] && [ ! -e $X/off ]; then
  setsid bash $D/ref1094.sh >> $X/ref.log 2>&1 &
  REF=$!; say "reference started, process group $REF"
fi
ref_alive() { [ -n "$REF" ] && kill -0 "$REF" 2>/dev/null; }
PAUSED=0
pause() { if [ $PAUSED = 0 ] && ref_alive; then kill -STOP -- "-$REF" 2>/dev/null; PAUSED=1; fi; }
resume() { if [ $PAUSED = 1 ]; then kill -CONT -- "-$REF" 2>/dev/null; PAUSED=0; fi; }
trap 'resume; ref_alive && kill -TERM -- "-$REF" 2>/dev/null; say "worker stopped by a signal"; exit 143' TERM INT
say "worker started"
while :; do
  work=0
  # the learned upscale first (about 10 min a first pass; the last device job waits for these six): the alley, the
  # hedgehog seed 42, ex1, in that order (message id 2138). Other first passes only with t1094/more.on.
  ks="fl-ca-s6 fl-c4-s42 fl-c1-s42"
  [ ! -e $D/more.on ] || ks="$ks $(ls $R/out/$S12-v1tm025/p1-*.safetensors 2>/dev/null | sed 's/.*\/p1-0[0-9][0-9]-//; s/\.safetensors$//' | sort -u | tr '\n' ' ')"
  for k in $ks; do
    for arm in 046 030; do
      O=$R/out/$S12-v1tm025; in=$O/p1-$arm-$k.safetensors; up=$O/up-$arm-$k.safetensors
      { [ -e $in ] && [ ! -e $up ] && [ ! -e $up.failed ]; } || continue
      pause; say "upscale $arm-$k starts"; t0=$(date +%s)
      if $PY $D/upscale1094.py --weights $UPW --in $in --out $O/part-$arm-$k.safetensors --width 1344 --height 768 \
           --threads 4 --log $D/upscale.jsonl >> $D/cpu1094.log 2>&1; then
        mv $O/part-$arm-$k.safetensors $up; say "upscale $arm-$k done in $(($(date +%s) - t0)) s"
      else
        say "upscale $arm-$k failed rc $?"; touch $up.failed
      fi
      work=1; break 2
    done
  done
  [ $work = 1 ] && continue
  # exports and measures wait for t1094/measure.on (set once AMENDMENT.txt is written and m1094.py knows the new names)
  [ -e $D/measure.on ] || { resume; sleep 20; continue; }
  for O in $R/out/$S12-v1tm025 $R/out/$S12-v1t; do
    [ -s $O/results.jsonl ] || continue
    st=$R/exports/.seen-$(basename $O)
    if [ ! -e $st ] || [ $O/results.jsonl -nt $st ]; then
      pause; touch -r $O/results.jsonl $st
      $PY -I $D/export1094.py $O $R/exports >> $D/cpu1094.log 2>&1 || say "export of $(basename $O) rc $?"
      work=1
    fi
  done
  if [ -s $R/exports/index.jsonl ] && { [ ! -e $R/exports/.measured ] || [ $R/exports/index.jsonl -nt $R/exports/.measured ]; }; then
    pause; touch -r $R/exports/index.jsonl $R/exports/.measured
    $PY $D/m1094.py auto >> $D/cpu1094.log 2>&1 || say "measures rc $?"
    work=1
  fi
  if [ -e $D/first.ready ] && [ ! -e $D/first.noted ]; then
    pause; touch $D/first.noted
    t=$($PY $D/m1094.py first 2>> $D/cpu1094.log)
    if [ -n "$t" ]; then ttp note "$t" >> $D/cpu1094.log 2>&1; ttp obligation progress o364 "t1094 first two-pass clip measured: $R/measures/measures.jsonl" >> $D/cpu1094.log 2>&1; fi
    say "first report note: ${#t} characters"
  fi
  if [ -s $R/measures/windows.json ] && { [ ! -e $R/measures/.fur ] || [ $R/measures/windows.json -nt $R/measures/.fur ]; }; then
    pause; touch -r $R/measures/windows.json $R/measures/.fur
    $PY $D/m1094.py fur >> $D/cpu1094.log 2>&1 || say "fur rc $?"
    work=1
  fi
  if [ -e $X/done ] && [ ! -e $X/measured ]; then
    touch $X/measured; $PY $D/m1094.py auto >> $D/cpu1094.log 2>&1 || say "measures of the reference rc $?"
    work=1
  fi
  [ $work = 1 ] && continue
  [ -e $D/chain1094.done ] && [ ! -e $D/measures.settled ] && { touch $D/measures.settled; say "chain ended; nothing left to export, upscale or measure"; }
  resume
  if [ -n "$REF" ] && ! ref_alive && [ ! -e $X/done ] && [ ! -e $X/failed ]; then
    wait $REF; echo "rc $? $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST')" > $X/failed; say "reference ended without its clip: $(cat $X/failed)"
  fi
  # the reference's measured rate, once: the quickest of its first blocks (a pause can stretch a block)
  if [ ! -e $X/rate.noted ] && [ "$(grep -c 'forward 1 block' $X/p1.log 2>/dev/null)" -ge 4 ]; then
    b=$(grep 'forward 1 block' $X/p1.log | head -6 | awk '{ for (i = 2; i <= NF; i++) if ($i == "s") { v = $(i - 1) + 0; if (m == "" || v < m) m = v } } END { printf "%.0f", m }')
    touch $X/rate.noted
    ttp note "task 1094 fp32 reference (hedgehog seed 42, text job, 4 s = 107 frames, first pass 736x416, 4 threads on cores 16-23 through fasth3-cpu): measured $b s a block at $(TZ=America/Los_Angeles date '+%H:%M PST'), 50 blocks a forward, so about $((b * 50 / 60)) min a forward at this size and 8 forwards in the first pass. The second pass (3 forwards at 1344x768) has 3.4 times the tokens, about 11 times the attention work a forward; a 10 s clip has 2.25 times the tokens of the 4 s one again, so a 10 s reference cannot end by 08:00 PST: the 4 s reference runs first. It is paused while the device path's upscales and exports use the 4 threads." >> $D/cpu1094.log 2>&1 || true
  fi
  if [ -e $D/chain1094.done ] && ! ref_alive; then say "worker ends: chain ended, nothing left, reference $([ -e $X/done ] && echo done || echo not running)"; break; fi
  sleep 30
done
