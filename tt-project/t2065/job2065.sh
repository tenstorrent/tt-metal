#!/bin/bash
# task 2065: one device job on blx04 through its broker (modelled on task 2058's job2058.sh).
# HyperFlow 8 forwards, 10 s 1344x768, as served, on the tree of the head to be pushed (11f4a10239ba).
# Arms (set per request by drive2065.py, one model load): nosink = his Sol settings (H3_SOL_ATTN=1 TAU=1.25
# DENSE_STEPS=0 DENSE_LAYERS=0), sink = the same + H3_SOL_SINKS=1, default = no Sol key at all.
# usage: job2065.sh <phase st|se|bt|be> <budget s 150..570>
#   st  text, single clips: nosink s42-44, sink s42-44, default s42
#   se  first + last, single clips: nosink s42-44, sink s42-44
#   bt  text, 10 requests at once per arm (seeds 42-51), both arms
#   be  first + last, 10 requests at once per arm, both arms
# Every submit renders into a fresh try folder, so a pair is never split across jobs.
# exit 0 complete, 7 try again, 6 give up, 2/3 bad call or missing file.
set -u
PHASE=${1:?phase}; BUDGET=${2:?budget}
START=$(date +%s)
Q=/home/smarton/fasth3/data/t2065; D=$Q/job
PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin
MP=/home/smarton/models/minimax-h3; F=/home/smarton/fasth3/data/flash
AD=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
CASES=$D/cases1762t.json
PIC=/home/smarton/fasth3/data/exabox/stage-b03u08-1210T085607
FRAME=$PIC/ex4-first.png; END=$PIC/ex4-last.png
W=$Q/tree-11f4a10239ba; B=/home/smarton/fasth3/data/builds/91b739f8f40b; CACHE=$Q/dit_ours; SHA=11f4a10239ba
DRV=$D/drive2065.py
BATCH=0; EST=0,0
T=st1-n243-t; E=ex4-n243-e
case $PHASE in
  st) PLAN="nosink:$T-s42,nosink:$T-s43,nosink:$T-s44,sink:$T-s42,sink:$T-s43,sink:$T-s44,default:$T-s42";;
  se) PLAN="nosink:$E-s42,nosink:$E-s43,nosink:$E-s44,sink:$E-s42,sink:$E-s43,sink:$E-s44";;
  bt) PLAN="$T-s42"; BATCH=10; EST=13.2,13.7;;
  be) PLAN="$E-s42"; BATCH=10; EST=14.6,15.6;;
  *) echo "job2065: unknown phase $PHASE"; exit 2;;
esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "job2065: budget $BUDGET outside 150..570"; exit 2; }
for f in $W/pytest.ini $B/build_Release/lib $CACHE/minimax-h3 $DRV $CASES $FRAME $END $MP $F/fl2va_bf16 $AD; do
  [ -e $f ] || { echo "job2065: missing $f"; exit 3; }
done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
OUT=$Q/out
mkdir -p $Q/cwd $Q/tmp $OUT
[ -e $OUT/complete-$PHASE ] && { echo "job2065: $PHASE complete already: $(cat $OUT/complete-$PHASE)"; exit 0; }
[ -e $OUT/failed-$PHASE ] && { echo "job2065: $PHASE failed earlier: $(head -c 300 $OUT/failed-$PHASE)"; exit 6; }
N=$(( $(cat $OUT/tries-$PHASE 2>/dev/null || echo 0) + 1 )); echo $N > $OUT/tries-$PHASE
MAXT=3
if [ $N -gt $MAXT ]; then
  echo "$MAXT jobs of 570 s did not finish phase $PHASE" > $OUT/failed-$PHASE
  cat $OUT/failed-$PHASE; exit 6
fi
O=$OUT/$PHASE-$N; KEEP=/home/smarton/fasth3/private/t2065/clips/$PHASE-$N
mkdir -p $O $KEEP
rm -f $O/stop

source $PYBIN/activate
source /home/smarton/fasth3/data/t2029/unset.inc
unset MINIMAX_H3_SOL_ATTN MINIMAX_H3_SOL_TAU MINIMAX_H3_SOL_SINK MINIMAX_H3_SOL_PREFIX MINIMAX_H3_SOL_LENGTH_TENSOR \
  MINIMAX_H3_SOL_K_CHUNK MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE MINIMAX_H3_DYNAMIC_LENGTH LTX_TRACED H3_SOL_DENSE_BLOCKS \
  TT_METAL_OPERATION_TIMEOUT_SECONDS MINIMAX_H3_AUDIO_T_SHARD TT_DIT_HOST_WEIGHT_CACHE MINIMAX_H3_WARMUP_SKIP_DECODE_WARM \
  MINIMAX_H3_DIT_FSDP H3_SOL_SINKS H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$CACHE MINIMAX_H3_FLASH_PATH=$F
# as served on today's tip (task 2058's arm bh): the model is loaded with Sol off, the driver sets each arm's keys
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export MINIMAX_H3_AUDIO_T_SHARD=0 TT_DIT_HOST_WEIGHT_CACHE=1 MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0

JDL=$((START + BUDGET - 30))
if [ -n "${BROKER_JOB_DEADLINE:-}" ] && [ $((BROKER_JOB_DEADLINE - 30)) -lt $JDL ]; then JDL=$((BROKER_JOB_DEADLINE - 30)); fi
trap 'touch $O/stop 2>/dev/null' TERM INT
aiclk() { echo "T2065 AICLK $1 $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ') load $(cut -d' ' -f1-3 /proc/loadavg) $(TZ=America/Los_Angeles date +%H:%M:%S) PST"; }
aiclk "start $PHASE try $N job $JOB" | tee -a $O/aiclk.txt
left=$((JDL - $(date +%s)))
[ $left -ge 120 ] || { echo "job2065: only $left s left"; exit 7; }
RUNLOG=$O/run-$PHASE-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
(
  cd $Q/cwd
  export T2065_STACK=ours T2065_MODEL=hf T2065_LABEL=$PHASE T2065_JOB=$JOB T2065_PLAN=$PLAN T2065_ROOT=$O
  export T2065_KEEP=$KEEP T2065_DEADLINE=$JDL T2065_STOP_FILE=$O/stop T2065_CASES=$CASES
  export T2065_TASK=t2va T2065_VOICE=
  export T2065_FRAME=$FRAME T2065_END=$END T2065_ADAPTER=$AD T2065_FLASH=$F T2065_SHA=$SHA
  export T2065_NO_LEAF=0 T2065_LEAF_NOTE=
  export T2065_BATCH=$BATCH T2065_BATCH_ARMS=nosink,sink T2065_BATCH_EST=$EST
  exec nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W \
    -p conftest -sv -p no:cacheprovider $DRV -k test_t2065 --timeout=$((left + 20)) > $RUNLOG 2>&1
) &
PID=$!
wait $PID; rc=$?
[ -e $O/stop ] && { wait $PID; rc=$?; }
aiclk "end $PHASE try $N job $JOB rc $rc" | tee -a $O/aiclk.txt
grep -n -m 3 -E "Traceback|Error|FAILED|refus" $RUNLOG | cut -c1-300
grep -E "^T2065 " $RUNLOG | cut -c1-900 | tail -n 40
grep -E "^T2065 BATCH " $RUNLOG | cut -c1-1500
if [ $BATCH != 0 ]; then
  n=$(grep -c "\"row\": \"batch\".*\"job\": \"$JOB\"" $O/batch.jsonl 2>/dev/null); n=${n:-0}
  [ "$n" = 2 ] && { echo "try $N job $JOB" > $OUT/complete-$PHASE; echo "job2065: $PHASE complete, both arms in job $JOB"; exit 0; }
else
  want=0; n=0
  for t in ${PLAN//,/ }; do want=$((want + 1)); [ -e $O/${t%%:*}-${t#*:}.json ] && n=$((n + 1)); done
  [ $n = $want ] && { echo "try $N job $JOB" > $OUT/complete-$PHASE; echo "job2065: $PHASE complete, $n clips in job $JOB"; exit 0; }
  echo "job2065: $PHASE try $N has $n of $want clips"
fi
echo "--- last 20 lines of $RUNLOG"; tail -n 20 $RUNLOG | cut -c1-300
exit 7
