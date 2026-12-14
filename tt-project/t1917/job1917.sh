#!/bin/bash
# t1917 box job on yyz2-d30u08, sent through the broker by templates/broker-box/send.sh (never run directly).
# job1917.sh <arms> [req a44|fl] [frames]
#   arms: "+"-joined, each <name>=<pass,pass,...>; the name picks the adapter (fl2v*: fl2v v1.3, ref2v*: ref2v v1.0),
#   a name ending in -off also turns our speed defaults off. Passes: free, first, fed, fedc, fede (drive1917.py).
#   req and frames hold for every arm of the job. For req fl the files are prompt.txt, first.jpg, last.jpg of $IN, or
#   the names in T1917_FL_PROMPT, T1917_FL_FIRST, T1917_FL_LAST of this job's environment (under $IN, or absolute).
# Each arm is one process (one model load); its set-up is forward-first unless its first pass is `first`
# (capture-first: about 140 s more before its first forward). Codes: 0 done, 6 an arm failed, 7 stopped, 75 nothing opened.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1917
W=$T/t1908/tree-c1386094baad; WANT=c1386094baad; B=$T/build-a29b7b89691c
KP=$W # kernel sources path: the kernel cache is keyed by this path and warm here
SPEC=${1:?arms}; REQ=${2:-a44}; FRAMES=${3:-243}; VSHIFT=${4:-12.0}   # arg 4: the video shift (served: ref2v 12, fl2v v1.3 6)
DRV=$Q/bin/drive1917.py; IN=$T/t1908/in
CPU=$Q/in/cpu; [ "$REQ" = a44 ] || CPU=$Q/in/cpu-$REQ$FRAMES
L=$T/models/lightx2v-h3-turbo
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1917: not yyz2-d30u08; nothing opened"; exit 75; }
for f in $DRV $IN/a44/first.jpg $IN/a44/prompt.txt $IN/first.jpg $IN/prompt.txt $W/COMMIT $W/pytest.ini $B/build_Release/lib \
  $L/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors $L/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
  $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "job1917: missing $f; nothing opened"; exit 75; }
done
FLENV=
for v in T1917_FL_PROMPT T1917_FL_FIRST T1917_FL_LAST; do
  x=${!v:-}; [ -n "$x" ] || continue
  case $x in *[!A-Za-z0-9_./-]*) echo "job1917: $v is not a plain file name; nothing opened"; exit 75 ;; esac
  FLENV="$FLENV $v=$x"
done
if [ "$REQ" = fl ]; then
  for x in "${T1917_FL_PROMPT:-prompt.txt}" "${T1917_FL_FIRST:-first.jpg}" "${T1917_FL_LAST:-last.jpg}"; do
    case $x in /*) f=$x ;; *) f=$IN/$x ;; esac
    [ -s "$f" ] || { echo "job1917: missing $f; nothing opened"; exit 75; }
  done
fi
for A in $(echo $SPEC | tr + " "); do
  PS=${A#*=}; [ "$PS" != "$A" ] || PS=free; i=0
  for p in $(echo $PS | tr , " "); do
    i=$((i + 1))
    case $p in
      free | fed | fedc | fede) ;;
      first) [ $i = 1 ] || { echo "job1917: pass first can only lead its arm ($A); nothing opened"; exit 75; } ;;
      *) echo "job1917: unknown pass $p in $A; nothing opened"; exit 75 ;;
    esac
    case $p in fed*) [ -s $CPU/forward00.pt ] || { echo "job1917: pass $p asked, no $CPU/forward00.pt; nothing opened"; exit 75; } ;; esac
    [ $p != fede ] || [ -s $CPU/embeds.pt ] || { echo "job1917: pass fede asked, no $CPU/embeds.pt; nothing opened"; exit 75; }
  done
done
SHA=$(cut -c1-12 $W/COMMIT); [ "$SHA" = "$WANT" ] || { echo "job1917: tree is $SHA, not $WANT; nothing opened"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c "^[0-9]"); [ "$N" = 32 ] || { echo "job1917: $N chips, not 32; nothing opened"; exit 75; }
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "job1917: devices are masked here; nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else MASK=; fi
NOW=$(date +%s); DL=$((${BROKER_JOB_DEADLINE:-$((NOW + 540))} - 30)); left=$((DL - NOW))
[ $left -ge 200 ] || { echo "job1917: only $left s left; nothing opened"; exit 75; }
O=$Q/out/${BROKER_JOB_TAG:-run}; mkdir -p $O $Q/cwd $Q/home $T/tmp/job; rm -f $O/stop
exec > >(tee -a $O/job.log) 2>&1
echo "job1917 $SPEC req $REQ frames $FRAMES tree $SHA left $left s load $(cut -d" " -f1 /proc/loadavg)${FLENV:+ fl files:$FLENV}"
STOP=0; PID=; trap 'STOP=1; touch $O/stop; [ -n "$PID" ] && kill -TERM $PID 2> /dev/null' TERM INT HUP; trap ":" PIPE
PYT="$T/venv/bin/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1917"
MENV="MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_VIDEO_SHIFT=$VSHIFT MINIMAX_H3_AUDIO_SHIFT=3.0"
bad=0
for A in $(echo $SPEC | tr + " "); do
  [ $STOP = 0 ] || break
  ARM=${A%%=*}; PASSES=${A#*=}; [ "$PASSES" != "$A" ] || PASSES=free
  case $ARM in
    fl2v*) LORA=$L/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors ;;
    ref2v*) LORA=$L/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors ;;
    *) echo "job1917: arm $ARM names no adapter"; bad=1; break ;;
  esac
  KEY=
  case $ARM in *-off) KEY="MINIMAX_H3_ADALN_PRECOMPUTE=0 MINIMAX_H3_FOLD_NORM_WEIGHT=0 MINIMAX_H3_PROMPT_REUSE=0 MINIMAX_H3_KEYFRAME_REUSE=0 LTX_TRACED=0" ;; esac
  now=$(date +%s); share=$((DL - now)); NEED=300
  [ $share -ge $NEED ] || { echo "job1917: arm $ARM has only $share s of $NEED; not started"; break; }
  rm -f $O/failed-$ARM $O/done-$ARM
  RUNLOG=$O/run-$ARM-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  (cd $Q/cwd && exec env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$KP PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 H3_SOL_ATTN=0 \
    $MENV TT_DIT_HOST_WEIGHT_CACHE=1 \
    TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0 $KEY \
    T1917_ROOT=$O T1917_IN=$IN T1917_LORA=$LORA T1917_ARM=$ARM T1917_REQ=$REQ T1917_PASSES=$PASSES T1917_CPU=$CPU \
    T1917_FRAMES=$FRAMES T1917_DEADLINE=$((DL - 60)) $FLENV \
    nice -n 5 timeout --foreground -k 10 $((share + 10)) $PYT --timeout=$((share + 5)) > $RUNLOG 2>&1) &
  PID=$!; wait $PID; rc=$?; if [ $STOP = 1 ]; then wait $PID; rc=$?; fi; PID=
  end=$(date +%s)
  echo "=== arm $ARM passes $PASSES rc $rc took $((end - now)) s, ended $((end - NOW)) s into the job, log $RUNLOG"
  echo "--- first error lines"; grep -n -m 3 -E "Error|FAILED|Traceback|refus|TIMEOUT" $RUNLOG | cut -c1-300
  echo "--- prompt"; grep -a -h -o -E "(PROMPT_LEN|EMBEDS_PCC) .*" $RUNLOG | cut -c1-200 | head -n 10
  echo "--- rows"; grep -a -E "T1917 (ROW|FAILED|PASS)" $RUNLOG | sed "s/^.*T1917 /T1917 /" | cut -c1-560 | head -n 20
  echo "--- last 12 lines"; tail -n 12 $RUNLOG | cut -c1-300
  if [ -e $O/failed-$ARM ] || { [ $rc != 0 ] && [ ! -e $O/done-$ARM ]; }; then bad=1; echo "job1917: arm $ARM failed; later arms not started"; break; fi
done
echo "job1917 ends, load $(cut -d" " -f1 /proc/loadavg)"
[ $bad = 1 ] && exit 6
[ $STOP = 1 ] && exit 7
exit 0
