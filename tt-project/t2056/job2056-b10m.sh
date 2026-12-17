#!/bin/bash
# Task 2056: one blx04 broker job of the 10-at-once decode tile overlap pair on LightX2V h3-fast (lx, 4 forwards) or
# HyperFlow h3-hyperflow (hf, 8 forwards), start picture, 10 s 1344x768: arm srv (key unset, overlap 64) and arm ov32
# (H3_VAE_TILE_OVERLAP=32), each a block of one untimed clip and 10 requests back to back; the driver sets the key
# before each clip, so the key is never in the job's env. The model keys are those of the lane body run2056-box.sh.
# blx04 because the lane yyz2-c21u08 is down (12-17 01:35 PST its broker held the device: chip(s) left PCIe bus; from
# 01:36 PST no ssh banner). Where both arms do not fit in a job (hf), the job ends after the first arm with exit 7 and
# the next job runs the other arm (the driver skips an arm whose batch row is in the root).
# A job ends itself before its limit: 600 s, never more (user msg #945).
# usage: job2056-b10m.sh <lx|hf> <budget s 150..570>
# exit: 0 both arms done, 6 failed, 7 cut by the budget or a stop (send the same job again), 2 bad arguments,
#       3 a path is missing.
set -uo pipefail
START=$(date +%s); M=${1:?model lx|hf}; BUDGET=${2:?budget s}
Q=/home/smarton/fasth3/data/t2056; B=/home/smarton/fasth3/data/builds/91b739f8f40b; W=$Q/tree-0f426385c2fe
MP=/home/smarton/models/minimax-h3; PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; A=/home/smarton/models/lightx2v-h3-turbo
CACHE=/home/smarton/fasth3/data/t2028/dit_cache; DRV=$Q/job/drive2056.py; UNSET=/home/smarton/fasth3/data/t2029/unset.inc
IN=$Q/in/start; O=$Q/out/$M-b10; KILL="timeout --foreground -k 10"
case $M in
  lx) CS=12; AD=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors ;;
  hf) CS=20.5; AD=$A/minimax_h3_hyperflow_8step_v1.0.safetensors ;;
  *) echo "T2056: model '$M' is not lx or hf"; exit 2 ;;
esac
{ [[ $BUDGET =~ ^[0-9]+$ ]] && [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T2056 budget outside 150..570"; exit 2; }
LEAF=transformer_resident_adaln_$(basename $AD .safetensors)
for f in $DRV $Q/job/fasth3_ab.py $W/pytest.ini $W/COMMIT $B/build_Release/lib $IN/home.png $IN/prompt.txt $PYBIN/python \
  $CACHE/minimax-h3/text_encoder $MP $AD $UNSET; do
  [ -e $f ] || { echo "T2056 missing $f"; exit 3; }
done
ls -d $CACHE/minimax-h3/${LEAF}_*/ > /dev/null 2>&1 || { echo "T2056: no weight cache leaf $CACHE/minimax-h3/${LEAF}_*"; exit 3; }
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
source $PYBIN/activate
source $UNSET
unset MINIMAX_H3_FLASH_LOWRES_JOB MINIMAX_H3_LOWRES_SIZE MINIMAX_H3_FLASH_VOICE_OWN_LENGTH MINIMAX_H3_FLASH_AUDIO_LIMIT H3_SOL_DENSE_BLOCKS \
  MINIMAX_H3_FLASH_STEPS_JOB MINIMAX_H3_AGMM_TABLE_FLOOR H3_VAE_TILE_OVERLAP MINIMAX_H3_FLASH_PATH MINIMAX_H3_FLASH_VOICE_PINS \
  MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$CACHE
export MINIMAX_H3_AUDIO_T_SHARD=0 TT_DIT_HOST_WEIGHT_CACHE=1 H3_SOL_ATTN=0 MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_LOWRES_STEPS=0
case $M in
  lx) export MINIMAX_H3_VIDEO_SHIFT=6.0 ;;
  hf) export MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0 ;;
esac
mkdir -p $Q/cwd $Q/tmp $O; rm -f $O/stop
[ -e $O/complete ] && { echo "T2056 $M-b10: already complete"; exit 0; }
[ -e $O/failed ] && { echo "T2056 $M-b10: failed earlier ($(head -c 100 $O/failed)); remove $O/failed to send again"; exit 6; }
JDL=$((START + BUDGET - 30))
[ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
trap 'touch $O/stop 2>/dev/null' TERM INT
aiclk() { echo "T2056 aiclk $1 (MHz, lowest and highest chip): $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' '), load $(cut -d' ' -f1-3 /proc/loadavg)"; }
left=$((JDL - $(date +%s)))
echo "T2056 job $JOB $M-b10 tree $(cat $W/COMMIT): $left s, load $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
aiclk before
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
(
  cd $Q/cwd
  export T2056_BATCH_FIT=1 T2056_MODEL=$M T2056_BATCH=10 T2056_CLIP_S=$CS T2056_ROOT=$O T2056_IN=$IN T2056_ADAPTER=$AD T2056_DEADLINE=$JDL T2056_TAG=$JOB
  exec nice -n 5 $KILL $((left + 25)) $PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest \
    -sv -p no:cacheprovider $DRV -k test_t2056 --timeout=$((left + 20)) > $RUNLOG 2>&1
) &
PID=$!
while kill -0 $PID 2>/dev/null; do sleep 20 & wait $!; echo "hb $(( $(date +%s) - START )) s load1 $(cut -d" " -f1 /proc/loadavg)"; done
wait $PID; rc=$?
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -E "T2056 ROW" $RUNLOG | grep -E '"row": "(batch|cut|skip|complete)"' | cut -c1-600 | head -n 12
echo "T2056 $M-b10 rc $rc after $(( $(date +%s) - START )) s, log $RUNLOG"
aiclk after
[ -e $O/complete ] && exit 0
tail -n 20 $RUNLOG | cut -c1-300
[ -e $O/failed ] && exit 6
[ $rc = 0 ] && exit 7
exit 6
