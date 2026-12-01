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
# one learned upscale at a time runs as a child of this script (about 10 min a first pass); an export or a measure
# stops it for its length (SIGSTOP to that one pid, SIGCONT after), so a new clip is measured at once
UPID=; UARM=; UKEY=; UT0=0
up_alive() { [ -n "$UPID" ] && kill -0 "$UPID" 2>/dev/null; }
hold() { pause; if up_alive; then kill -STOP "$UPID" 2>/dev/null; fi; }
release() { if up_alive; then kill -CONT "$UPID" 2>/dev/null; else resume; fi; }
trap 'resume; up_alive && { kill -CONT "$UPID"; kill -TERM "$UPID"; } 2>/dev/null; ref_alive && kill -TERM -- "-$REF" 2>/dev/null; say "worker stopped by a signal"; exit 143' TERM INT
say "worker started"
O=$R/out/$S12-v1tm025
while :; do
  work=0
  if [ -n "$UPID" ] && ! up_alive; then
    up=$O/up-$UARM-$UKEY.safetensors
    if wait $UPID && [ -s $O/part-$UARM-$UKEY.safetensors ]; then
      mv $O/part-$UARM-$UKEY.safetensors $up; say "upscale $UARM-$UKEY done in $(($(date +%s) - UT0)) s (wall, with its pauses)"
    else
      say "upscale $UARM-$UKEY failed"; touch $up.failed
    fi
    UPID=; work=1
  fi
  # exports and measures wait for t1094/measure.on (set once AMENDMENT.txt is written and m1094.py knows the new names)
  if [ -e $D/measure.on ]; then
  for OO in $R/out/$S12-v1tm025 $R/out/$S12-v1t; do
    [ -s $OO/results.jsonl ] || continue
    st=$R/exports/.seen-$(basename $OO)
    if [ ! -e $st ] || [ $OO/results.jsonl -nt $st ]; then
      hold; touch -r $OO/results.jsonl $st
      $PY -I $D/export1094.py $OO $R/exports >> $D/cpu1094.log 2>&1 || say "export of $(basename $OO) rc $?"
      work=1
    fi
  done
  # the first report waits for a look at the mid-clip stills (update 06:25 PST 12-01): a wake posts it and makes
  # first.posted; until then no other clip is measured
  gate=0; if [ -e $D/first.ready ] && [ ! -e $D/first.posted ]; then gate=1; fi
  if [ $gate = 0 ] && { [ ! -e $R/exports/.measured ] || [ $R/exports/index.jsonl -nt $R/exports/.measured ]; }; then
    hold; if [ -s $R/exports/index.jsonl ]; then touch -r $R/exports/index.jsonl $R/exports/.measured; else touch $R/exports/.measured; fi
    $PY $D/m1094.py auto >> $D/cpu1094.log 2>&1 || say "measures rc $?"
    work=1
  fi
  if [ $gate = 1 ] && [ ! -e $D/first.waitsaid ]; then
    touch $D/first.waitsaid; say "first alley two-pass clip measured: the first report waits for the look at its mid-clip stills"
  fi
  if [ -s $R/measures/windows.json ] && { [ ! -e $R/measures/.fur ] || [ $R/measures/windows.json -nt $R/measures/.fur ]; }; then
    hold; touch -r $R/measures/windows.json $R/measures/.fur
    $PY $D/m1094.py fur >> $D/cpu1094.log 2>&1 || say "fur rc $?"
    work=1
  fi
  if [ -e $X/done ] && [ ! -e $X/measured ]; then
    hold; touch $X/measured; $PY $D/m1094.py auto >> $D/cpu1094.log 2>&1 || say "measures of the reference rc $?"
    work=1
  fi
  fi
  # the next learned upscale: the alley's two arms, then the hedgehog seed 42 and ex1 on the 896x512 arm, then their
  # 736x416 arm (message id 2138: the alley first). Other first passes only with t1094/more.on.
  if [ -z "$UPID" ]; then
    ks="046:fl-ca-s6 030:fl-ca-s6 046:fl-c4-s42 046:fl-cx-s42 030:fl-c4-s42 030:fl-cx-s42"  # cx: the chat agent's ex1 (case 1 left out)
    [ ! -e $D/more.on ] || ks="$ks $(ls $O/p1-*.safetensors 2>/dev/null | sed 's/.*\/p1-\(0[0-9][0-9]\)-/\1:/; s/\.safetensors$//' | tr '\n' ' ')"
    for ak in $ks; do
      arm=${ak%%:*}; k=${ak#*:}; in=$O/p1-$arm-$k.safetensors; up=$O/up-$arm-$k.safetensors
      { [ -e $in ] && [ ! -e $up ] && [ ! -e $up.failed ]; } || continue
      pause; say "upscale $arm-$k starts"; UT0=$(date +%s); UARM=$arm; UKEY=$k
      $PY $D/upscale1094.py --weights $UPW --in $in --out $O/part-$arm-$k.safetensors --width 1344 --height 768 \
        --threads 4 --log $D/upscale.jsonl >> $D/cpu1094.log 2>&1 &
      UPID=$!; work=1; break
    done
  fi
  release
  [ $work = 1 ] && { sleep 2; continue; }
  [ -e $D/chain1094.done ] && [ -z "$UPID" ] && [ ! -e $D/measures.settled ] && { touch $D/measures.settled; say "chain ended; nothing left to export, upscale or measure"; }
  if [ -n "$REF" ] && ! ref_alive && [ ! -e $X/done ] && [ ! -e $X/failed ]; then
    wait $REF; echo "rc $? $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST')" > $X/failed; say "reference ended without its clip: $(cat $X/failed)"
  fi
  # the reference's measured rate, once: the quickest of its first blocks (a pause can stretch a block)
  if [ ! -e $X/rate.noted ] && [ "$(grep -c 'forward 1 block' $X/p1.log 2>/dev/null)" -ge 4 ]; then
    b=$(grep 'forward 1 block' $X/p1.log | head -6 | awk '{ for (i = 2; i <= NF; i++) if ($i == "s") { v = $(i - 1) + 0; if (m == "" || v < m) m = v } } END { printf "%.0f", m }')
    touch $X/rate.noted
    ttp note "task 1094 fp32 reference (hedgehog seed 42, text job, 4 s = 107 frames, first pass 736x416, 4 threads on cores 16-23 through fasth3-cpu): measured $b s a block at $(TZ=America/Los_Angeles date '+%H:%M PST'), 50 blocks a forward, so about $((b * 50 / 60)) min a forward at this size and 8 forwards in the first pass. The second pass (3 forwards at 1344x768) has 3.4 times the tokens, about 11 times the attention work a forward; a 10 s clip has 2.25 times the tokens of the 4 s one again, so a 10 s reference cannot end by 08:00 PST: the 4 s reference runs first. It is paused while the device path's upscales and exports use the 4 threads." >> $D/cpu1094.log 2>&1 || true
  fi
  if [ -e $D/chain1094.done ] && [ -z "$UPID" ] && ! ref_alive; then say "worker ends: chain ended, nothing left, reference $([ -e $X/done ] && echo done || echo not running)"; break; fi
  sleep 10
done
