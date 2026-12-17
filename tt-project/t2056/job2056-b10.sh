#!/bin/bash
# Task 2056: one blx04 broker job of the decode tile overlap pair on HyperFlow-Flash voice + picture (10 s 1344x768,
# 6 forwards, as served: MINIMAX_H3_FLASH_VOICE_PINS=0): arm srv (key unset, overlap 64) and arm ov32
# (H3_VAE_TILE_OVERLAP=32) in one process, alternated per seed; the driver sets the key before each clip, so the key
# is never in the job's env. A job ends itself before its limit: 600 s, never more (user msg #945).
# usage: job2056-b10.sh (the 10-at-once job: drive2056.py _run_batch, rows only) <budget s 150..570>
# exit: 0 every seed done, 6 failed, 7 cut by the budget or a stop (send the same job again), 2 bad arguments,
#       3 a path is missing.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}
Q=/home/smarton/fasth3/data/t2056; B=/home/smarton/fasth3/data/builds/91b739f8f40b; W=$Q/tree-0f426385c2fe
F=/home/smarton/fasth3/data/flash; MP=/home/smarton/models/minimax-h3; PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin
CACHE=/home/smarton/fasth3/data/t2003/dit_cache_ref; DRV=$Q/job/drive2056.py; UNSET=/home/smarton/fasth3/data/t2029/unset.inc
IN=$Q/in/flash; O=$Q/out/flash-b10; KILL="timeout --foreground -k 10"
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T2056 budget outside 150..570"; exit 2; }
for f in $DRV $Q/job/fasth3_ab.py $W/pytest.ini $W/COMMIT $B/build_Release/lib $IN/first.png $IN/last.png $IN/prompt.txt \
  $IN/voice.wav $PYBIN/python $CACHE $MP $F/ref2va_bf16 $UNSET; do
  [ -e $f ] || { echo "T2056 missing $f"; exit 3; }
done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
source $PYBIN/activate
source $UNSET
unset MINIMAX_H3_FLASH_LOWRES_JOB MINIMAX_H3_LOWRES_SIZE MINIMAX_H3_FLASH_VOICE_OWN_LENGTH MINIMAX_H3_FLASH_AUDIO_LIMIT H3_SOL_DENSE_BLOCKS \
  MINIMAX_H3_FLASH_STEPS_JOB MINIMAX_H3_AGMM_TABLE_FLOOR H3_VAE_TILE_OVERLAP
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$CACHE
# the voice + picture form as the serving project builds Flash (task 2052's served arm)
export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_FLASH_PATH=$F MINIMAX_H3_FLASH_VOICE_PINS=0
mkdir -p $Q/cwd $Q/tmp $O; rm -f $O/stop
[ -e $O/complete ] && { echo "T2056 flash: already complete"; exit 0; }
[ -e $O/failed ] && { echo "T2056 flash: failed earlier ($(head -c 100 $O/failed)); remove $O/failed to send again"; exit 6; }
JDL=$((START + BUDGET - 30))
[ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
trap 'touch $O/stop 2>/dev/null' TERM INT
aiclk() { echo "T2056 aiclk $1 (MHz, lowest and highest chip): $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' '), load $(cut -d' ' -f1-3 /proc/loadavg)"; }
left=$((JDL - $(date +%s)))
echo "T2056 job $JOB flash tree $(cat $W/COMMIT): $left s, load $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
aiclk before
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
(
  cd $Q/cwd
  export T2056_MODEL=flash T2056_BATCH=10 T2056_CLIP_S=17 T2056_ROOT=$O T2056_IN=$IN T2056_FLASH=$F T2056_DEADLINE=$JDL T2056_TAG=$JOB
  exec nice -n 5 $KILL $((left + 25)) $PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest \
    -sv -p no:cacheprovider $DRV -k test_t2056 --timeout=$((left + 20)) > $RUNLOG 2>&1
) &
PID=$!
while kill -0 $PID 2>/dev/null; do sleep 20 & wait $!; echo "hb $(( $(date +%s) - START )) s load1 $(cut -d" " -f1 /proc/loadavg)"; done
wait $PID; rc=$?
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -E "T2056 ROW" $RUNLOG | cut -c1-600 | head -n 30
echo "T2056 flash rc $rc after $(( $(date +%s) - START )) s, log $RUNLOG"
aiclk after
[ -e $O/complete ] && exit 0
tail -n 20 $RUNLOG | cut -c1-300
[ -e $O/failed ] && exit 6
[ $rc = 0 ] && exit 7
exit 6
