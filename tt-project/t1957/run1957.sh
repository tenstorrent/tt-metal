#!/bin/bash
# Task 1957: one blx04 broker job, the condition buffer's two arms in one process.
#   bash run1957.sh <budget s> <label> [voice,lx | voice | lx | check]
# voice: ErosMax fast (v1t, serving's keys), base pipeline, ref2va, a voice + first + last, encoder split on, 4 forwards.
# lx:    LightX2V (Turbo pipeline + the ref2v adapter, none of the ErosMax keys), a sheet + first + last. Runs last and
#        only with 120 s left; the job's exit code is the voice process's.
# Arms and steps: drive1957.py. From task 1949's run1949.sh (same tree base, build, inputs, caches and keys).
set -uo pipefail
BUDGET=${1:?budget s}; L=${2:?label}; PROCS=${3:-voice,lx}
START=$(date +%s); STOP=0
Q=/home/smarton/fasth3/data/t1957; S=/home/smarton/fasth3/data/t1942; B=/home/smarton/fasth3/data/builds/91b739f8f40b; W=$Q/tree
IN=/home/smarton/fasth3/private/voice-ref/set-woman; VOICE=$S/in/voiceB-ref.wav; DIT=$S/dit_cache
LXIN=/home/smarton/fasth3/data/t1857/in-B; LXDIT=$Q/dit_lx
ADAPTER=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
V1T=/home/sulphur/models/v1/v1t.safetensors; UPS=/home/sulphur/models/v1/upscaler.safetensors
MP=/home/smarton/models/minimax-h3
PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10"
DRV=$Q/job/drive1957.py
LEAF=$DIT/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget $BUDGET outside 150..570"; exit 2; }
NEED="$DRV $W/COMMIT $W/pytest.ini $B/build_Release/lib $PYBIN/python $Q/job/unset.inc $MP/transformer_ref"
case $PROCS in *voice*|check) NEED="$NEED $IN/first.jpg $IN/last.jpg $Q/job/prompt-long.txt $V1T $UPS $VOICE $LEAF/proj_in.weight.tensorbin $DIT/minimax-h3/text_encoder" ;; esac
case $PROCS in *lx*|check) NEED="$NEED $LXIN/sheet.png $LXIN/first.png $LXIN/last.png $LXIN/prompt.txt $ADAPTER $LXDIT/minimax-h3/text_encoder" ;; esac
for f in $NEED; do [ -e $f ] || { echo "missing $f"; exit 3; }; done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
mkdir -p $Q/cwd $Q/tmp $Q/out/$L
[ -z "$(ls $Q/cwd | grep -E '^(ttnn|tt_metal)$')" ] || { echo "$Q/cwd holds a package folder"; exit 3; }
source $PYBIN/activate
source $Q/job/unset.inc; unset MINIMAX_H3_WARMUP_SPLIT_VOICE MINIMAX_H3_CONDITION_SHORT_ROWS MINIMAX_H3_PROMPT_KEYFRAMES
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_MODEL_PATH=$MP
DL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $DL ] || DL=$((BROKER_JOB_DEADLINE - 30))
export PYTHONPATH=$W:$B/ttnn:$B/tools
PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1957"
if [ "$PROCS" = check ]; then cd $Q/cwd && T1957_ROOT=$Q/tmp T1957_IN=$IN T1957_PROC=voice exec $PYT --collect-only -q; fi
trap 'STOP=1; for p in voice lx; do touch $Q/out/$L/$p/stop 2>/dev/null; done' TERM INT
run_proc() {  # <proc> <deadline>
  local P=$1 D=$2 O=$Q/out/$L/$1
  mkdir -p $O; [ -e $O/done ] && return 0
  rm -f $O/stop $O/failed $O/stopped
  local left=$((D - $(date +%s)))
  [ $left -ge 120 ] || { touch $O/stopped; echo "T1957 $L/$P: $left s left, not started"; return 7; }
  echo "T1957 $L/$P: tree $(cat $W/COMMIT), job $JOB, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  local RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  ( cd $Q/cwd && export T1957_ROOT=$O T1957_PROC=$P T1957_DEADLINE=$D
    if [ $P = voice ]; then
      export T1957_IN=$IN T1957_VOICE=$VOICE T1957_PROMPT=$Q/job/prompt-long.txt T1957_RUNG=79872 MINIMAX_H3_AUDIO_T_SHARD=1 \
        TT_DIT_CACHE_DIR=$DIT H3_TRANSFORMER_FILE=$V1T H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_LOWRES_UPSCALER=$UPS H3_SOL_ATTN=0 \
        MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi \
        MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
    else
      export T1957_IN=$LXIN T1957_ADAPTER=$ADAPTER TT_DIT_CACHE_DIR=$LXDIT
    fi
    exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; local r=$?
  [ $STOP = 1 ] && { wait $PID; r=$?; }
  echo "T1957 $L/$P: pytest rc $r, $(grep -c . $O/rows.jsonl 2>/dev/null || echo 0) rows, done=$([ -e $O/done ] && echo yes || echo no), log $RUNLOG"
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  tail -n 12 $RUNLOG | cut -c1-300
  [ -e $O/done ] && return 0
  { [ $r = 0 ] || [ $r = 124 ] || [ -e $O/stopped ]; } && return 7
  [ ! -e $O/failed ] && grep -qE 'Timeout >|\+\+\+ Timeout' $RUNLOG && return 7
  return 6
}
r1=0; r2=-
case $PROCS in voice,lx) run_proc voice $((DL - 150)); r1=$? ;; voice) run_proc voice $DL; r1=$? ;; esac
case $PROCS in *lx) [ $STOP = 1 ] || { run_proc lx $DL; r2=$?; } ;; esac
echo "T1957 end after $(($(date +%s) - START)) s, voice rc $r1, lx rc $r2"
[ $PROCS = lx ] && r1=$r2
exit $r1
