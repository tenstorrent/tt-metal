#!/bin/bash
# Task 2003: bash job2003.sh <budget s> <voice|default|fast>
# One Flash form, one process: warm clip (seed 41, not kept), then seed 42 with the sound kept per forward/stage
# (drive2003.py wraps task 1808's drive). Exit: 0 done, 7 stopped or out of time (resend), 6 failed, 3 file missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; FORM=${2:?form}
Q=/home/smarton/fasth3/data/t2003; B=/home/smarton/fasth3/data/builds/91b739f8f40b
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2003; ND=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2003-notes/tt-project/t2003; S1808=/home/smarton/fasth3/tt-metal/tt-project/t1808; D1808=$Q/job
IN=/home/smarton/fasth3/data/flash-voice-authors/in/voice; F=/home/smarton/fasth3/data/flash
MP=/home/smarton/models/minimax-h3; PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10"
DRV=$Q/job/drive2003.py
# the drive runs from outside the tree: two conftests in one pytest run clash on --tt-arch
mkdir -p $Q/job && cp -f $ND/drive2003.py $Q/job/ && cp -f $S1808/drive1808.py $Q/job/
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T2003: budget $BUDGET outside 150..570"; exit 2; }
case $FORM in
  voice)   TASK=ref2va; ARMS=a2; FW=6; CACHE=$Q/dit_cache_ref; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0" ;;
  voicerows) TASK=ref2va; ARMS=a2; FW=6; CACHE=$Q/dit_cache_ref; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_CONDITION_SHORT_ROWS=0" ;;
  voicefix) TASK=ref2va; ARMS=a2; FW=6; CACHE=$Q/dit_cache_ref; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0" ;;
  voicepad) TASK=ref2va; ARMS=a2; FW=6; CACHE=$Q/dit_cache_ref; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T2003_VOICE_PAD=1" ;;
  voicenofloor) TASK=ref2va; ARMS=a2; FW=6; CACHE=$Q/dit_cache_ref; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_AGMM_TABLE_FLOOR=0" ;;
  voiceown3) TASK=ref2va; ARMS=a2; FW=6; CACHE=$Q/dit_cache_ref; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_FLASH_VOICE_OWN_LENGTH=1 T2003_SEEDS=43,44 T2003_LEAN=1" ;;
  voicepad3) TASK=ref2va; ARMS=a2; FW=6; CACHE=$Q/dit_cache_ref; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T2003_SEEDS=43,44 T2003_LEAN=1" ;;
  clipvoice) TASK=ref2va; ARMS=a2; FW=6; CACHE=$Q/dit_cache_ref; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T2003_SEEDS=42,43,44 T2003_LEAN=1 T2003_RAW=1" ;;
  clipvoicedn) TASK=ref2va; ARMS=a2; FW=6; CACHE=$Q/dit_cache_ref; IN=/home/smarton/fasth3/data/flash-voice-dn/in/voice; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T2003_SEEDS=42,43,44 T2003_LEAN=1 T2003_RAW=1" ;;
  cliptext43) TASK=t2va; ARMS=at; FW=6; CACHE=$Q/dit_cache_fl; extra="T2003_SEEDS=43,44 T2003_LEAN=1 T2003_RAW=1" ;;
  voicelong) TASK=ref2va; ARMS=a2; FW=6; CACHE=$Q/dit_cache_ref; IN=/home/smarton/fasth3/data/flash-voice-long/in/voice; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T2003_SEEDS=43,44 T2003_LEAN=1 T2003_RAW=1" ;;
  voicefinal) TASK=ref2va; ARMS=a2; FW=6; CACHE=$Q/dit_cache_ref; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T2003_SEEDS=42,43,44 T2003_LEAN=1 T2003_RAW=1" ;;
  clipvoiceoff) TASK=ref2va; ARMS=a2; FW=6; CACHE=$Q/dit_cache_ref; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T2003_SEEDS=42 T2003_LEAN=1 T2003_RAW=1 MINIMAX_H3_FLASH_AUDIO_LIMIT=off" ;;
  cliptext) TASK=t2va; ARMS=at; FW=6; CACHE=$Q/dit_cache_fl; extra="T2003_LEAN=1 T2003_RAW=1" ;;
  clipfast) TASK=t2va; ARMS=at; FW=4; CACHE=$Q/dit_cache_fl; extra="MINIMAX_H3_FLASH_STEPS_JOB=4 H3_SOL_DENSE_JOB=1 MINIMAX_H3_LOWRES_STEPS=0 T2003_LEAN=1 T2003_RAW=1" ;;
  default) TASK=t2va; ARMS=at; FW=6; CACHE=$Q/dit_cache_fl; extra="" ;;
  fast)    TASK=t2va; ARMS=at; FW=4; CACHE=$Q/dit_cache_fl; extra="MINIMAX_H3_FLASH_STEPS_JOB=4 H3_SOL_DENSE_JOB=1 MINIMAX_H3_LOWRES_STEPS=0" ;;
  nofloor) TASK=t2va; ARMS=at; FW=6; CACHE=$Q/dit_cache_fl; extra="MINIMAX_H3_AGMM_TABLE_FLOOR=0" ;;
  lofi6)   TASK=t2va; ARMS=at; FW=6; CACHE=$Q/dit_cache_fl; extra="MINIMAX_H3_SDPA_LOFI_FORWARDS=6" ;;
  lowres0) TASK=t2va; ARMS=at; FW=6; CACHE=$Q/dit_cache_fl; extra="MINIMAX_H3_LOWRES_STEPS=0" ;;
  dense)   TASK=t2va; ARMS=at; FW=6; CACHE=$Q/dit_cache_fl; extra="H3_SOL_DENSE_JOB=1" ;;
  card)    TASK=t2va; ARMS=at; FW=6; CACHE=$Q/dit_cache_fl; extra="MINIMAX_H3_AGMM_TABLE_FLOOR=0 H3_SOL_DENSE_JOB=1 MINIMAX_H3_LOWRES_STEPS=0" ;;
  *) echo "T2003: form $FORM unknown"; exit 2 ;;
esac
for f in $DRV $D1808/drive1808.py $W/pytest.ini $B/build_Release/lib $IN/first.png $IN/prompt.txt $IN/voice.wav $PYBIN/python \
    $CACHE/minimax-h3/text_encoder $MP/transformer $F/fl2va_bf16 $F/ref2va_bf16 $Q/unset.inc; do
  [ -e $f ] || { echo "T2003: missing $f"; exit 3; }
done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
mkdir -p $Q/cwd $Q/tmp
source $PYBIN/activate
source $Q/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$CACHE
for kv in $extra; do export "$kv"; done
export MINIMAX_H3_FLASH_PATH=$F T1808_FLASH=$F T1808_ARMS=$ARMS T1808_TASK=$TASK T1808_IN_VOICE=$IN T1808_IN_PICS=$IN
export T2003_DIR=$D1808 T2003_FORWARDS=$FW T1808_SHA=$(git -C $W rev-parse --short=12 HEAD) T1808_BUILD=91b739f8f40b
JDL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
O=$Q/out/$FORM; mkdir -p $O; rm -f $O/stop $O/failed
export T1808_ROOT=$O T1808_DEADLINE=$JDL
STOP=0; trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
left=$((JDL - $(date +%s)))
[ $left -ge 120 ] || { echo "T2003 $FORM: $left s left, nothing started"; exit 7; }
PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t2003"
echo "T2003 $FORM: task $TASK arms $ARMS fw $FW tree $T1808_SHA job $JOB $left s load $(cut -d' ' -f1 /proc/loadavg) $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; r=$?
[ $STOP = 1 ] && { wait $PID; r=$?; }
echo "T2003 $FORM: pytest rc $r, done=$([ -e $O/done ] && echo yes || echo no), log $RUNLOG"
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -e "T1808 ROW" -e "T1808 loaded" -e "T1808 stops" -e "T1808 FAILED" -e "T1808 leaf" -e "T2003" $RUNLOG | cut -c1-400 | head -n 20
tail -n 6 $RUNLOG | cut -c1-300
echo "T2003 end after $(($(date +%s) - START)) s"
if [ -e $O/done ]; then exit 0; elif [ -e $O/failed ]; then exit 6; else exit 7; fi
