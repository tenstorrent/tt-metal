#!/bin/bash
# t1926 job on yyz2-d30u08 (through the broker only), from task 1925's job1931b.sh: one LightX2V voice + first + last clip
# per arm, each arm a process of its own (drive1926.py), then a few timed new-voice encodes.
# usage: job1931b.sh <tree dir> <sha12> <build dir> <arms> [req: voice] [mesh: tree|serving] [model: lx] [big: 1|0] [trace_denoise: 0|1] [kernel root build dir]
# arms: lazy (transformer, then the clip) and first (audio decode traces captured before the first forward), both with
#   MINIMAX_H3_AUDIO_T_SHARD=0 (split off); lazyd and firstd: the same with the key unset (the preset's default);
#   enctest: the tree's own device test test_audio_encode_as_the_pipeline_builds_it.
# Every arm stops itself 110 s before the job's limit (a cold kernel cache: the job then ends with 0 and is sent
# again); an arm that cannot end before that is not started. No arm is ended by the broker.
# Codes: 0 every arm ended or was not started for time, 7 stopped on time, 75 nothing opened, 6 an arm failed.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1931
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
DRV=$Q/bin/two1931.py; IN=$T/t1891/in
LORA=$T/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
[ "${5:-voice}" = voice ] || LORA=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors  # as served for t2va
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1931b: not yyz2-d30u08; nothing opened"; exit 75; }
for f in $DRV $IN/male0.wav $IN/first.jpg $IN/last.jpg $IN/prompt.txt $W/COMMIT $W/pytest.ini $B/build_Release/lib $HB/tt_metal $HB/runtime \
  $LORA $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "job1931b: missing $f; nothing opened"; exit 75; }
done
SHA=$(cut -c1-12 $W/COMMIT); [ "$SHA" = "$WANT" ] || { echo "job1931b: tree is $SHA, not $WANT; nothing opened"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c "^[0-9]"); [ "$N" = 32 ] || { echo "job1931b: CHIPS $N of 32; nothing opened"; exit 75; }
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "job1931b: devices are masked here; nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else MASK=; fi
echo "job1931b: host libraries $B, kernel root $HB, kernel sources $KP"
NOW=$(date +%s); DL=$((${BROKER_JOB_DEADLINE:-$((NOW + 540))} - 30)); left=$((DL - NOW))
[ $left -ge 200 ] || { echo "job1931b: only $left s left; nothing opened"; exit 75; }
O=$Q/out/${BROKER_JOB_TAG:-run}; mkdir -p $O $Q/cwd $Q/home $T/tmp/job; rm -f $O/stop
exec > >(tee -a $O/job.log) 2>&1
STOP=0; PID=; trap 'STOP=1; touch $O/stop; [ -n "$PID" ] && kill -TERM $PID 2> /dev/null' TERM INT HUP; trap ":" PIPE
PYT="$T/venv/bin/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1908"
MENV="MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0"
# t1931 job two: the serving project's 2+2 keys (its note e9ba7c794024f936), set per request by the driver right
# before the clip; the learned upscaler's file is read at the pipeline build
UP=$T/models/upscaler/upscaler.safetensors; STEPS=${T1931_STEPS:-3}
REQENV=MINIMAX_H3_SAMPLER=lcm,MINIMAX_H3_LOWRES_SCALE=2/3,MINIMAX_H3_LOWRES_UPSCALE=learned,MINIMAX_H3_REFINE_STEPS=2,MINIMAX_H3_LOWRES_STEPS=2
[ -s $UP ] || { echo "job1931b: no upscaler file $UP; nothing opened"; exit 75; }
bad=0
echo "job1931b tree $SHA build $(basename $B) arms $ARMS req $REQ mesh $MESH model $MODEL left $left s load $(cut -d" " -f1 /proc/loadavg)"
# the stop margin: 110 s for a pass that may compile kernels (a stop waits for the op at hand), less only on a warm cache
MARGIN=${T1926_MARGIN:-110}
for ARM in $(echo $ARMS | tr , " "); do
  if [ -e $O/done-$ARM ] && [ ! -e $O/warmstop-$ARM ] && [ ! -e $O/failed-$ARM ]; then echo "job1931b: arm $ARM ended in an earlier job of this tag; kept"; continue; fi
  if [ $ARM = off2 ] && cmp -s $O/frames-off.npy $O/frames-on.npy && cmp -s $O/sound-off.npy $O/sound-on.npy; then echo "job1931b: the off and on clips are byte-equal; the repeat arm off2 is not needed"; continue; fi
  [ $STOP = 0 ] || break
  OFF="MINIMAX_H3_AUDIO_T_SHARD=0"; KEY=; SETUP=$ARM; NEED=185
  case $ARM in off | off2) KEY=$OFF; SETUP=lazy; NEED=150 ;; on | on2) SETUP=lazy; NEED=150 ;;
    enctest) NEED=120 ;; *) echo "job1931b: arm $ARM unknown"; exit 7 ;; esac
  NEED=${T1926_NEED:-$NEED}
  [ ${LASTS:-0} -gt $NEED ] && NEED=$((LASTS + 15)); A0=$(date +%s)  # the arm before took longer than the guess
  B1=$BIG; case $ARM in lazy | first) ;; *) B1=0 ;; esac # the full norm input and output as task 1891's job 398 had them
  # every arm may run until MARGIN s before the job's limit, where it stops itself; one that needs more is not started
  now=$(date +%s); share=$((DL - now))
  [ $share -ge $((NEED + MARGIN)) ] || { echo "job1931b: arm $ARM has only $share s of $NEED + $MARGIN; not started"; short=1; break; }
  rm -f $O/failed-$ARM $O/done-$ARM $O/warmstop-$ARM  # a resend of a tag starts each arm clean (c3: a stale failed-lazy failed the rerun)
  RUNLOG=$O/run-$ARM-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  RUN="nice -n 5 $PYT --timeout=0"
  # the tree's own device test has no stop of its own: enctest1926.py gives it one at the same limit
  [ $ARM = enctest ] && RUN="nice -n 5 $T/venv/bin/python -u -X faulthandler $Q/bin/enctest1926.py -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=0 $W/models/tt_dit/tests/models/minimax_h3/test_audio_minimax_h3.py -k test_audio_encode_as_the_pipeline_builds_it"
  (cd $Q/cwd && exec env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$HB TT_METAL_KERNEL_PATH=$KP PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK $RR \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 H3_SOL_ATTN=0 \
    $MENV TT_DIT_HOST_WEIGHT_CACHE=1 \
    TT_METAL_OPERATION_TIMEOUT_SECONDS=60 $KEY \
    MINIMAX_H3_LOWRES_UPSCALER=$UP T1908_STEPS=$STEPS T1908_REQENV=$REQENV T1931_SAVE=1 T1908_ROOT=$O T1908_IN=$IN T1908_LORA=$LORA T1908_ARM=$ARM T1908_SETUP=$SETUP T1908_REQ=$REQ T1908_MESH=$MESH \
    T1908_MODEL=$MODEL T1908_FLASH=$T/models/flash T1908_BIG=$B1 T1908_TRACE=$TRACE T1908_FRAMES=243 T1908_SELFSTOP=$((DL - MARGIN)) QUIET_SH=${QUIET_SH:-} QUIET_DIR=${QUIET_DIR:-} QUIET_TAG=${QUIET_TAG:-} T1926_TRIES=0 \
    $RUN > $RUNLOG 2>&1) &
  PID=$!; wait $PID; rc=$?; if [ $STOP = 1 ]; then wait $PID; rc=$?; fi; PID=
  echo "=== arm $ARM rc $rc after $(($(date +%s) - now)) s (share $share s) log $RUNLOG"
  echo "--- first error lines"; grep -n -m 3 -E "Error|FAILED|Traceback|refus|TIMEOUT" $RUNLOG | cut -c1-300
  echo "--- rows"; grep -E "T1908 (ROW|FAILED)" $RUNLOG | sed "s/^.*T1908 /T1908 /" | cut -c1-420 | head -n 12
  echo "--- t_factor"; grep -h -E "t_factor=|PERF audio_encode pipeline build|[0-9]+ (passed|failed|skipped)" $RUNLOG | sed "s/^.*| //" | cut -c1-200 | head -n 8
  echo "--- kernels"; grep -h "JIT cache stats" $RUNLOG | sed "s/^.*JIT cache stats/JIT cache stats $ARM/" | cut -c1-120
  echo "--- last 12 lines"; tail -n 12 $RUNLOG | cut -c1-300
  LASTS=$(($(date +%s) - A0))
  if [ -e $O/failed-$ARM ] || { [ $rc != 0 ] && [ ! -e $O/done-$ARM ]; }; then bad=1; echo "job1931b: arm $ARM failed; later arms not started"; break; fi
  # the arm stopped itself at its own limit (a cold kernel cache): the job ends here with 0 and is sent again
  [ -e $O/warmstop-$ARM ] && { echo "job1931b: arm $ARM stopped itself at its limit; later arms not started"; short=1; break; }
done
echo "job1931b ends after $(($(date +%s) - NOW)) s load $(cut -d" " -f1 /proc/loadavg)"
[ $bad = 1 ] && exit 6
[ $STOP = 1 ] && exit 7
[ ${short:-0} = 1 ] && exit 7  # an arm was not started for time: send the same tag again
exit 0
