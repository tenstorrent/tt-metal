#!/bin/bash
# Task 2003 on yyz2-c21u08 (body of a broker job sent with templates/broker-box/send.sh): bash run2003-box.sh <budget s> <default|fast|nofloor|lofi6|lowres0|dense|card>
# Same as job2003.sh (blx04) with the lane's paths and env -i. Exit: 0 done, 7 stopped/out of time, 6 failed, 3 file missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; FORM=${2:?form}
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2003; K=91b739f8f40b; B=$T/build-$K; W=$T/tree-${T2003_TREE:-b8e76868a126}
IN=$Q/in; F=$T/models/flash; MP=$T/models/minimax-h3; PY=$T/venv/bin
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T2003: budget $BUDGET outside 150..570"; exit 2; }
case $FORM in
  default) FW=6; extra="" ;;
  fast)    FW=4; extra="MINIMAX_H3_FLASH_STEPS_JOB=4 H3_SOL_DENSE_JOB=1 MINIMAX_H3_LOWRES_STEPS=0" ;;
  nofloor) FW=6; extra="MINIMAX_H3_AGMM_TABLE_FLOOR=0" ;;
  lofi6)   FW=6; extra="MINIMAX_H3_SDPA_LOFI_FORWARDS=6" ;;
  lowres0) FW=6; extra="MINIMAX_H3_LOWRES_STEPS=0" ;;
  dense)   FW=6; extra="H3_SOL_DENSE_JOB=1" ;;
  card)    FW=6; extra="MINIMAX_H3_AGMM_TABLE_FLOOR=0 H3_SOL_DENSE_JOB=1 MINIMAX_H3_LOWRES_STEPS=0" ;;
  *) echo "T2003: form $FORM unknown"; exit 2 ;;
esac
for f in $Q/job/drive2003.py $Q/job/drive1808.py $W/COMMIT $W/pytest.ini $B/build_Release/lib $IN/first.png $IN/prompt.txt $PY/python $F/fl2va_bf16 $MP \
    $T/cache/dit/minimax-h3/transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json; do
  [ -e $f ] || { echo "T2003: missing $f"; exit 3; }
done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
DL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $DL ] || DL=$((BROKER_JOB_DEADLINE - 30))
O=$Q/out/$FORM; mkdir -p $O $Q/tmp $Q/cwd; rm -f $O/stop $O/failed
STOP=0; trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
left=$((DL - $(date +%s)))
[ $left -ge 120 ] || { echo "T2003 $FORM: $left s left, nothing started"; exit 7; }
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
echo "T2003 $FORM (c21u08): fw $FW tree $(cut -c1-12 $W/COMMIT) job $JOB $left s load $(cut -d' ' -f1 /proc/loadavg) $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
( cd $Q/cwd && exec timeout --foreground -k 10 $((left + 25)) env -i PATH=$PY:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$Q/tmp LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools:$B PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit MINIMAX_H3_MODEL_PATH=$MP MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 $extra \
  MINIMAX_H3_FLASH_PATH=$F T1808_FLASH=$F T1808_ARMS=at T1808_TASK=t2va T1808_ROOT=$O T1808_IN_VOICE=$IN T1808_IN_PICS=$IN T1808_DEADLINE=$DL \
  T1808_SHA=$(cut -c1-12 $W/COMMIT) T1808_BUILD=$K T2003_DIR=$Q/job T2003_FORWARDS=$FW \
  $PY/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $Q/job/drive2003.py -k test_t2003 \
  --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; r=$?
[ $STOP = 1 ] && { wait $PID; r=$?; }
echo "T2003 $FORM: pytest rc $r, done=$([ -e $O/done ] && echo yes || echo no), log $RUNLOG"
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -E "T1808 (ROW|loaded|stops|FAILED|leaf)|T2003" $RUNLOG | cut -c1-400 | head -n 20
tail -n 6 $RUNLOG | cut -c1-300
echo "T2003 end after $(($(date +%s) - START)) s"
if [ -e $O/done ]; then exit 0; elif [ -e $O/failed ]; then exit 6; else exit 7; fi
