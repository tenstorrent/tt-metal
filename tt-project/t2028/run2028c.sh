#!/bin/bash
# Task 2028 on the ErosMax lane of yyz2-c21u08: the body of one broker job (sent with templates/broker-box/send.sh,
# which wraps it in the kit's job.sh) = the ErosMax fast pair of Harry's clip, one model load: the same file, noise
# and keys, once returning the refine pass's sound (fixed) and once the first pass's (bad, MINIMAX_H3_REFINE_SOUND=off).
# It is run2028.sh's v1t stage with the lane's paths: the lane's tree of ltx-rt 4f60c90b109a (the second-pass sound
# fix d9b4f57fe8db is in it), build 91b739f8f40b, venv, ErosMax files, weight cache and kernel cache. Stages nothing.
# usage: run2028c.sh <budget s, 150..570> <label> v1t:<arms>:<seeds>
# Disk: /mnt/raid keeps 200 G free (message id 6345): nothing starts under 202 G; only clips, sound and logs are written.
# exit: 0 done, 7 stopped or out of time (send again: clips that are done are skipped), 6 failed,
#   75 refused before anything was opened (the line says REFUSED)
set -uo pipefail
START=$(date +%s); BUDGET=${1:-0}; L=${2:-nolabel}; shift 2 2>/dev/null
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2028; K=91b739f8f40b; B=$T/build-$K; TREE=4f60c90b109a; W=$T/tree-$TREE
V=$T/models/erosmax-v1; MP=$T/models/minimax-h3; PYBIN=$T/venv/bin; KILL="timeout --foreground -k 10"
DRV=$Q/job/drive2028.py; C=$T/cache/dit; LEAF=$C/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln
mkdir -p $Q/out $Q/cwd $Q/tmp || exit 75
JL=$Q/out/job-$L.log
say() { echo "$*" | tee -a $JL; }
refuse() { say "t2028: REFUSED $L: $*"; exit 75; }
free() { df -BG --output=avail $T 2>/dev/null | tail -n 1 | tr -dc 0-9; }
{ [[ $BUDGET =~ ^[0-9]+$ ]] && [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || refuse "budget outside 150..570"
[ $# = 1 ] && [ "${1%%:*}" = v1t ] || refuse "one stage, v1t:<arms>:<seeds>"
for f in $T/DONE-build-$K $T/DONE-check-$K $V/DONE-v1t $V/v1t.safetensors $V/upscaler.safetensors $DRV $Q/job/unset.inc \
    $Q/in/prompt.txt $Q/in/first.png $Q/in/last.png $B/build_Release/lib $MP $PYBIN/python $W/COMMIT $W/pytest.ini; do
  [ -e $f ] || refuse "missing $f"
done
[ "$(cut -c1-12 $W/COMMIT)" = "$TREE" ] || refuse "$W is not $TREE"
ls -d $LEAF/[!.]*/ > /dev/null 2>&1 || refuse "the ErosMax leaf is not in $LEAF"
F0=$(free); [[ $F0 =~ ^[0-9]+$ ]] || refuse "no free space reading of $T"
[ "$F0" -ge 202 ] || refuse "$T has $F0 G free, under 202 G"
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || refuse "cwd holds a tree"
ln -sfn $W/models $Q/cwd/models || refuse "no models link in cwd"  # kernel sources are looked up from the cwd
source $PYBIN/activate
source $Q/job/unset.inc
export HOME=$T/home TT_METAL_CACHE=$T/cache/jit  # the lane's kernel cache, as the lane's other jobs
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_AUDIO_T_SHARD=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
export MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$C T2028_IN=$Q/in T2028_KIND=plain
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$V/v1t.safetensors MINIMAX_H3_LOWRES_UPSCALER=$V/upscaler.safetensors
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
unset MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT T2028_ADAPTER T2028_FLASH
JDL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
STOP=0; RC=0
st=$1; M=v1t; R=${st#*:}; ARMS=${R%%:*}; SEEDS=${R#*:}
O=$Q/out/$M; mkdir -p $O
trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
say "t2028: job $L on $(hostname -s): $st; $F0 G free, build $K, tree $TREE, $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
miss=0; for a in ${ARMS//,/ }; do for s in ${SEEDS//,/ }; do [ -e $O/done-$a-s$s.json ] || miss=1; done; done
[ $miss = 1 ] || { say "t2028: $st: every clip is there"; exit 0; }
rm -f $O/stop $O/failed $O/done $O/stopped
left=$((JDL - $(date +%s)))
[ $left -ge 120 ] || { say "t2028: $st: not started, $left s left"; exit 7; }
export PYTHONPATH=$W:$B/ttnn:$B/tools T2028_ROOT=$O T2028_DEADLINE=$JDL T2028_ARMS=$ARMS T2028_SEEDS=$SEEDS
PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t2028"
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
say "t2028: $st: start, $left s left, tree $TREE, log $RUNLOG"
( cd $Q/cwd && exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; r=$?
[ $STOP = 1 ] && { wait $PID; r=$?; }
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300; tail -n 6 $RUNLOG | cut -c1-300
if [ -e $O/done ]; then say "t2028: $st: done"; echo "$TREE $L ${BROKER_JOB_ID:-}" > $O/tree-$ARMS.txt
elif [ -e $O/stopped ] || [ $STOP = 1 ]; then say "t2028: $st: stopped (rc $r)"; RC=7
else say "t2028: $st: failed (rc $r): $(grep -m 1 -E 'Error|FAILED|Traceback' $RUNLOG | cut -c1-200)"; RC=6; fi
say "t2028: job $L exit $RC after $(( $(date +%s) - START )) s, $(free) G free"
exit $RC
