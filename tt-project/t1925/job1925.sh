#!/bin/bash
# t1925 job (task 1908's job1908.sh with its folder changed; the driver is task 1908's, unchanged) on yyz2-d30u08 (through the broker only): one clip per arm, each arm a process of its own, with block 0's
# first norm of forward 0 dumped on every chip (drive1908.py).
# usage: job1925.sh <tree dir> <sha12> <build dir> <arms> [req: voice|fl|text] [mesh: tree|serving] [model: lx|flash] [big: 1|0] [trace_denoise: 0|1] [kernel root build dir]
# arms: lazy (transformer, then the clip), first (audio decode traces captured before the first forward), lazy0 and first0
#   (the same with MINIMAX_H3_ADALN_PRECOMPUTE=0), tabfirst (AdaLN tables allocated, then as first),
#   first32 (first with the fix prototype: the prepared AdaLN rows projected 32 a call).
# Codes: 0 every arm ended or was not started for time, 7 stopped on time, 75 nothing opened, 6 an arm failed.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1925
# Kernel sources are read from one path for every tree: the kernel cache is keyed by this path and it is warm here
# (the trees differ in one dispatch kernel only, cq_dispatch_subordinate.cpp; the build is the same for both).
KP=$T/t1908/tree-c1386094baad
W=${1:?tree}; WANT=${2:?sha}; B=${3:?build}; ARMS=${4:-lazy,first}; REQ=${5:-voice}; MESH=${6:-tree}; MODEL=${7:-lx}; BIG=${8:-1}; TRACE=${9:-0}
# 10th argument: the build root the kernels are compiled under (compiler, includes, firmware), when it is not the
# build whose host libraries run: a build with a cold kernel cache then runs on the warm cache of a build whose
# kernel-side files are the same
HB=${10:-$B}
# the runtime takes its root from TT_METAL_RUNTIME_ROOT, else from where the ttnn package lies (the build dir)
RR=; [ "$HB" = "$B" ] || RR="TT_METAL_RUNTIME_ROOT=$HB"
DRV=$Q/bin/drive1908.py; IN=$Q/in
LORA=$T/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
[ "${5:-voice}" = voice ] || LORA=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors  # as served for t2va
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1925: not yyz2-d30u08; nothing opened"; exit 75; }
for f in $DRV $IN/male0.wav $IN/first.jpg $IN/last.jpg $IN/prompt.txt $W/COMMIT $W/pytest.ini $B/build_Release/lib $HB/tt_metal $HB/runtime \
  $LORA $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "job1925: missing $f; nothing opened"; exit 75; }
done
SHA=$(cut -c1-12 $W/COMMIT); [ "$SHA" = "$WANT" ] || { echo "job1925: tree is $SHA, not $WANT; nothing opened"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c "^[0-9]"); [ "$N" = 32 ] || { echo "job1925: CHIPS $N of 32; nothing opened"; exit 75; }
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "job1925: devices are masked here; nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else MASK=; fi
echo "job1925: host libraries $B, kernel root $HB, kernel sources $KP"
NOW=$(date +%s); DL=$((${BROKER_JOB_DEADLINE:-$((NOW + 540))} - 30)); left=$((DL - NOW))
[ $left -ge 200 ] || { echo "job1925: only $left s left; nothing opened"; exit 75; }
O=$Q/out/${BROKER_JOB_TAG:-run}; mkdir -p $O $Q/cwd $Q/home $T/tmp/job; rm -f $O/stop
exec > >(tee -a $O/job.log) 2>&1
STOP=0; PID=; trap 'STOP=1; touch $O/stop; [ -n "$PID" ] && kill -TERM $PID 2> /dev/null' TERM INT HUP; trap ":" PIPE
PYT="$T/venv/bin/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1908"
MENV="MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0"
if [ "$MODEL" = eros ]; then # ErosMax as served: file v1t in the pruned layout, two passes (8 small + 3 full, lcm)
  V1T=$T/models/v1/v1t.safetensors; UP=$T/models/upscaler/upscaler.safetensors
  for f in $V1T $UP $T/models/minimax-h3/transformer; do [ -e $f ] || { echo "job1925: missing $f; nothing opened"; exit 75; }; done
  MENV="H3_TRANSFORMER_FILE=$V1T H3_TRANSFORMER_LAYOUT=comfy_pruned H3_VAE_TILE_OVERLAP=32 MINIMAX_H3_QKV_MM_FIDELITY=hifi2"
  MENV="$MENV MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi"
  MENV="$MENV MINIMAX_H3_LOWRES_UPSCALER=$UP T1908_DUMP=0 T1908_STEPS=9"
  MENV="$MENV T1908_REQENV=MINIMAX_H3_SAMPLER=lcm,MINIMAX_H3_LOWRES_SCALE=2/3,MINIMAX_H3_LOWRES_UPSCALE=learned,MINIMAX_H3_REFINE_STEPS=3,MINIMAX_H3_LOWRES_STEPS=8"
fi
bad=0
echo "job1925 tree $SHA build $(basename $B) arms $ARMS req $REQ mesh $MESH model $MODEL left $left s load $(cut -d" " -f1 /proc/loadavg)"
LATER=$(echo $ARMS | tr , " " | wc -w)
for ARM in $(echo $ARMS | tr , " "); do
  [ $STOP = 0 ] || break
  KEY=; SETUP=$ARM; NEED=185
  case $ARM in lazy) NEED=140 ;; first | tabfirst) ;; lazy0) SETUP=lazy; KEY="MINIMAX_H3_ADALN_PRECOMPUTE=0"; NEED=140 ;;
    first0) SETUP=first; KEY="MINIMAX_H3_ADALN_PRECOMPUTE=0" ;;
    first32) SETUP=first; KEY="T1908_PROJ32=1" ;; *) echo "job1925: arm $ARM unknown"; exit 7 ;; esac
  B1=$BIG; case $ARM in lazy | first) ;; *) B1=0 ;; esac # the full norm input and output only where the CPU norm reads them
  # the share: what is left less 140 s for each later arm; if that is under the arm's need, all that is left
  # (a cold kernel cache: job 293's first arm compiled 255 sound-decode kernels and ran out of 260 s)
  LATER=$((LATER - 1)); now=$(date +%s); share=$((DL - now - 140 * LATER)); [ $share -ge $NEED ] || share=$((DL - now))
  [ $share -ge $NEED ] || { echo "job1925: arm $ARM has only $share s of $NEED; not started"; break; }
  rm -f $O/failed-$ARM $O/done-$ARM $O/warmstop-$ARM  # a resend of a tag starts each arm clean (c3: a stale failed-lazy failed the rerun)
  RUNLOG=$O/run-$ARM-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  (cd $Q/cwd && exec env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$HB TT_METAL_KERNEL_PATH=$KP PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK $RR \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 H3_SOL_ATTN=0 \
    $MENV TT_DIT_HOST_WEIGHT_CACHE=1 \
    TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0 $KEY \
    T1908_ROOT=$O T1908_IN=$IN T1908_LORA=$LORA T1908_ARM=$ARM T1908_SETUP=$SETUP T1908_REQ=$REQ T1908_MESH=$MESH \
    T1908_MODEL=$MODEL T1908_FLASH=$T/models/flash T1908_BIG=$B1 T1908_TRACE=$TRACE T1908_FRAMES=${T1908_FRAMES:-243} T1908_SELFSTOP=$((now + ${T1925_STOP_AFTER:-$((share - 110))})) \
    nice -n 5 $PYT --timeout=0 > $RUNLOG 2>&1) &
  PID=$!; wait $PID; rc=$?; if [ $STOP = 1 ]; then wait $PID; rc=$?; fi; PID=
  echo "=== arm $ARM rc $rc after $(($(date +%s) - now)) s (share $share s) log $RUNLOG"
  echo "--- first error lines"; grep -n -m 3 -E "Error|FAILED|Traceback|refus|TIMEOUT" $RUNLOG | cut -c1-300
  echo "--- rows"; grep -E "T1908 (ROW|FAILED)" $RUNLOG | sed "s/^.*T1908 /T1908 /" | cut -c1-420 | head -n 12
  echo "--- adaln"; grep -m 3 -i "adaLN tables" $RUNLOG | cut -c1-200
  echo "--- kernels"; grep -h "JIT cache stats" $RUNLOG | sed "s/^.*JIT cache stats/JIT cache stats $ARM/" | cut -c1-120
  echo "--- last 12 lines"; tail -n 12 $RUNLOG | cut -c1-300
  if [ -e $O/failed-$ARM ] || { [ $rc != 0 ] && [ ! -e $O/done-$ARM ]; }; then bad=1; echo "job1925: arm $ARM failed; later arms not started"; break; fi
  # the arm stopped itself at its own limit (a cold kernel cache): the job ends here with 0 and is sent again
  [ -e $O/warmstop-$ARM ] && { echo "job1925: arm $ARM stopped itself at its limit; later arms not started"; break; }
done
echo "job1925 ends after $(($(date +%s) - NOW)) s load $(cut -d" " -f1 /proc/loadavg)"
[ $bad = 1 ] && exit 6
[ $STOP = 1 ] && exit 7
exit 0
