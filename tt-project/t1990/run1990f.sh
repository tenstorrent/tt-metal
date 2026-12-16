#!/bin/bash
# Task 1990: the one blx04 broker job = the stage named, one model load (one process). A copy of task 1981's run script:
# the warm cache of task 1981 is read in place, the inputs are task 1940's (prompt.txt, home.png).
# usage: run1990.sh <budget s, 150..570> <label> <model:scene.arm.seed,scene.arm.seed,...>   (model: v1t; scene: momo | hedge; arm: a | a2 | b | wa | wb | pa | pb | sa | sb)
# exit: 0 all stages done, 7 a stage stopped or out of time, 6 a stage failed, 3 a file is missing, 2 usage
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; shift 2
Q=/home/smarton/fasth3/data/t1990; QM=/home/smarton/fasth3/data/t1986/in; QH=/home/smarton/fasth3/data/t1981/in; S=/home/smarton/fasth3/data/t1942; B=${T1990_BUILD:-/home/smarton/fasth3/data/builds/91b739f8f40b}; W=${T1990_TREE:-/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1990-land}
UPS=/home/sulphur/models/v1/upscaler.safetensors; V1T=/home/sulphur/models/v1/v1t.safetensors; Q7A=/home/sulphur/models/q7/q7a.safetensors
MP=/home/smarton/models/minimax-h3; PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10"
DRV=$Q/job/drive1990.py; C=/home/smarton/fasth3/data/t1981/dit_cache
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "t1990: budget outside 150..570"; exit 2; }
[ $# -ge 1 ] || { echo "t1990: no stage"; exit 2; }
for f in $DRV $Q/job/unset.inc $QM/prompt.txt $QM/home.png $QH/prompt.txt $QH/first.png $QH/last.png $W/.git $B/build_Release/lib $MP $C/minimax-h3; do
  [ -e $f ] || { echo "t1990: missing $f"; exit 3; }
done
[ "$(git -C $W rev-parse HEAD | cut -c1-12)" = "${T1990_HEAD:-d9b4f57fe8db}" ] || { echo "t1990: tree is not d9b4f57fe8db"; exit 3; }
for st in "$@"; do
  case ${st%%:*} in
    base) ;;
    v1t) for f in $V1T $UPS; do [ -e $f ] || { echo "t1990: missing $f"; exit 3; }; done ;;
    q7a) [ -e $Q7A ] || { echo "t1990: missing $Q7A"; exit 3; } ;;
    *) echo "t1990: unknown model in $st"; exit 2 ;;
  esac
done
mkdir -p $Q/cwd $Q/tmp
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "t1990: cwd holds a tree"; exit 3; }
source $PYBIN/activate
source $Q/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_AUDIO_T_SHARD=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$C T1990_IN_MOMO=$QM T1990_IN_HEDGE=$QH
MM="MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY"
JDL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
STOP=0; CUR=; PID=; RC=0
trap 'STOP=1; [ -z "$CUR" ] || touch $CUR/stop 2>/dev/null' TERM INT
for st in "$@"; do
  M=${st%%:*}; PLAN=${st#*:}; PLAN=${PLAN//./:}
  O=$Q/out/$M; mkdir -p $O; CUR=$O
  miss=0; for x in ${PLAN//,/ }; do IFS=: read -r sc a s <<< "$x"; [ -e $O/done-$sc-$a-s$s.json ] || miss=1; done
  [ $miss = 1 ] || { echo "t1990: $st: every clip is there"; continue; }
  rm -f $O/stop $O/failed $O/done $O/stopped
  left=$((JDL - $(date +%s)))
  if [ $STOP = 1 ] || [ $left -lt 120 ]; then echo "t1990: $st: not started, $left s left"; touch $O/stopped; [ $RC = 6 ] || RC=7; continue; fi
  unset H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_LOWRES_STEPS $MM
  case $M in
    base) : ;;  # base H3 weights, the tree's full-checkpoint defaults (HiFi2), as serving builds 'h3'
    v1t) export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$V1T MINIMAX_H3_LOWRES_UPSCALER=$UPS
         export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi ;;
    q7a) export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$Q7A MINIMAX_H3_LOWRES_STEPS=0 ;;
  esac
  export T1990_ROOT=$O T1990_DEADLINE=$JDL T1990_PLAN=$PLAN
  PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1990"
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  echo "t1990: $st: start, $left s left, log $RUNLOG"
  ( cd $Q/cwd && exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; r=$?
  [ $STOP = 1 ] && { wait $PID; r=$?; }
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300; tail -n 6 $RUNLOG | cut -c1-300
  if [ -e $O/done ]; then echo "t1990: $st: done"
  elif [ -e $O/stopped ] || [ $STOP = 1 ]; then echo "t1990: $st: stopped (rc $r)"; [ $RC = 6 ] || RC=7
  else echo "t1990: $st: failed (rc $r)"; RC=6; fi
done
echo "t1990: job $L exit $RC after $(( $(date +%s) - START )) s"
exit $RC
