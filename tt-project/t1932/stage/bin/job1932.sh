#!/bin/bash
# Task 1932, on yyz2-d30u08, as the command of the broker kit's job.sh: task 1808's arm a2 (Flash, plain picture +
# voice, 6 forwards dense, seeds 42-44 behind one untimed clip) on the ltx-rt tip with serving's device set.
#   job1932.sh <tree> <sha12> <host libraries build> [<kernel root build>]
# Ends by itself: the driver stops between clips when the time left is under what the next clip needs (7: send
# again with the same tag, finished seeds are kept). 0 done, 7 stopped on time, 75 nothing opened, 6 failed.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1932; Q3=/mnt/raid/smarton/fasth3-t1793; F=$Q3/flash
KP=$T/t1908/tree-c1386094baad
W=${1:?tree}; WANT=${2:?sha}; B=${3:?build}; HB=${4:-$B}
RR=; [ "$HB" = "$B" ] || RR="TT_METAL_RUNTIME_ROOT=$HB"
DRV=$Q/bin/drive1932.py; BASE=$Q/bin/drive1808.py
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1932: not yyz2-d30u08; nothing opened"; exit 75; }
for f in $DRV $BASE $W/COMMIT $W/pytest.ini $W/conftest.py $B/build_Release/lib $HB/tt_metal $HB/runtime $KP \
  $Q3/in/voice/voice.wav $Q3/in/voice/first.png $Q3/in/voice/prompt.txt $Q3/in/pics $F/ref2va_bf16/config.json \
  $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "job1932: missing $f; nothing opened"; exit 75; }
done
(cd $Q/bin && sha256sum -c --quiet SHA256) || { echo "job1932: the staged files differ from their list; nothing opened"; exit 75; }
SHA=$(cut -c1-12 $W/COMMIT); [ "$SHA" = "$WANT" ] || { echo "job1932: tree is $SHA, wanted $WANT; nothing opened"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c "^[0-9]"); [ "$N" = 32 ] || { echo "job1932: $N chips, not 32; nothing opened"; exit 75; }
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "job1932: devices are masked here; nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else MASK=; fi
NOW=$(date +%s); DL=$((${BROKER_JOB_DEADLINE:-$((NOW + 540))} - 30)); left=$((DL - NOW))
[ $left -ge 200 ] || { echo "job1932: only $left s left; nothing opened"; exit 75; }
O=$Q/out/${BROKER_JOB_TAG:-run}; mkdir -p $O $Q/cwd $Q/home $T/tmp/job; rm -f $O/stop $O/stopped
exec > >(tee -a $O/job.log) 2>&1
echo "=== job1932 $(date -u +%FT%TZ) tree $SHA libraries $(basename $B) kernel root $(basename $HB) kernel path $(basename $KP) set serving (ring, 4352 B, l1_small 32768, 640 MiB) left $left s load $(cut -d' ' -f1-3 /proc/loadavg)"
STOP=0; PID=; BEAT=
trap 'STOP=1; touch $O/stop; [ -n "$PID" ] && kill -TERM $PID 2> /dev/null' TERM INT HUP; trap ":" PIPE
RUNLOG=$O/run-$(date +%H%M%S).log; t0=$(date +%s)
PYT="$T/venv/bin/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1932"
(cd $Q/cwd && exec env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$HB TT_METAL_KERNEL_PATH=$KP PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK $RR \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
  MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 \
  MINIMAX_H3_FLASH_PATH=$F T1808_FLASH=$F T1808_ARMS=a2 T1808_TASK=ref2va T1808_ROOT=$O T1808_IN_VOICE=$Q3/in/voice \
  T1808_IN_PICS=$Q3/in/pics T1808_SHEET= T1808_DEADLINE=$DL T1808_SHA=$SHA T1808_BUILD=$(basename $HB) \
  T1932_BASE=$BASE T1932_DUMP=$O/dump nice -n 5 $PYT --timeout=0 > $RUNLOG 2>&1) &
PID=$!
(while kill -0 $PID 2> /dev/null; do sleep 20; echo "beat $(($(date +%s) - t0)) s: $(tail -c 400 $RUNLOG | tr -d '\r' | tail -n 1 | cut -c1-150)"; done) &
BEAT=$!
wait $PID; rc=$?
if [ $STOP = 1 ]; then wait $PID; rc=$?; fi
PID=; kill $BEAT 2> /dev/null; wait $BEAT 2> /dev/null
echo "=== python rc $rc after $(($(date +%s) - t0)) s"
grep -n -m 3 -E "Error|FAILED|Traceback|refus|TIMEOUT" $RUNLOG | cut -c1-300
grep -h -E "T1808 loaded|T1808 ROW|T1932 DUMP|audio_t_shard|AUDIO_T_SHARD|shard" $RUNLOG | cut -c1-600 | tail -n 16
grep -h "JIT cache stats" $RUNLOG | tail -n 1 | cut -c1-300
tail -n 12 $RUNLOG | cut -c1-300
[ $rc = 0 ] && [ -e $O/done ] && exit 0
[ -e $O/stopped ] && exit 7
[ $STOP = 1 ] && exit 7
exit 6
