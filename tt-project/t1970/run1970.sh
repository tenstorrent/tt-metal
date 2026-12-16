#!/bin/bash
# Task 1970 job on the project host: bash run1970.sh <budget s> <label> [check]
# One A/B job, both arms in it: the same clips from two trees, one process a tree, the before tree first
# (ltx-rt 02551066d492, then the task's head 90c025da513e: the picture preparation on a host thread). Each process
# renders drive1970.py's blocks: 3 small + 1 full Euler first (what users get), then 3 small + 2 full LCM where the
# time is there; the second process renders the blocks the first one finished. Rows: out/<label>/<arm>/rows.jsonl.
# Exit 0 both processes whole, 6 failed, 7 stopped or out of time (the chain sends the whole job again).
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; CHECK=${3:--}
Q=/home/smarton/fasth3/data/t1970; T=/home/smarton/fasth3/data/t1942; B=/home/smarton/fasth3/data/builds/91b739f8f40b
DRV=$Q/job/drive1970.py; BEFORE=$Q/tree-02551066d492; AFTER=$Q/tree-90c025da513e
IN=/home/smarton/fasth3/data/t1912/in; V=/home/sulphur/models/v1
LEAF=$T/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "T1970: budget $BUDGET outside 150..570"; exit 2; }
for f in $DRV $Q/job/fasth3_ab.py $BEFORE/COMMIT $BEFORE/pytest.ini $AFTER/COMMIT $AFTER/pytest.ini $B/build_Release/lib \
    $IN/home.png $IN/prompt.txt $V/v1t.safetensors $V/upscaler.safetensors $LEAF/proj_in.weight.tensorbin \
    $T/dit_cache/minimax-h3/text_encoder $T/job/unset.inc; do
  [ -e $f ] || { echo "T1970: missing $f"; exit 3; }
done
O=$Q/out/$L; mkdir -p $Q/cwd $Q/tmp $O/before $O/after
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $T/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=$T/dit_cache H3_TRANSFORMER_FILE=$V/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
export MINIMAX_H3_LOWRES_UPSCALER=$V/upscaler.safetensors H3_SOL_ATTN=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}; DL=$((START + BUDGET - 30))
export T1970_IN=$IN
pyt() { echo "python -u -X faulthandler -m pytest -c $1/pytest.ini --rootdir=$1 -p conftest -sv -p no:cacheprovider $DRV -k test_t1970"; }
if [ "$CHECK" = check ]; then
  for W in $BEFORE $AFTER; do
    ( cd $Q/cwd && PYTHONPATH=$W:$B/ttnn:$B/tools:$B T1970_ARM=check T1970_ROOT=$O/check $(pyt $W) --collect-only -q ) || exit 4
  done
  exit 0
fi
STOP=0; PID=
trap 'STOP=1; touch $O/before/stop $O/after/stop 2>/dev/null' TERM INT
rm -f $O/before/stop $O/after/stop
proc() {  # proc <arm> <tree> <deadline, epoch s> <recipes>: 0 whole, 6 failed, 7 stopped or out of time
  local arm=$1 W=$2 dl=$3 rec=$4 o=$O/$1 left r log
  [ -e $o/done ] && { echo "T1970 $L $arm: done already"; return 0; }
  left=$((dl - $(date +%s)))
  [ $STOP = 0 ] && [ $left -ge 200 ] || { echo "T1970 $L $arm: not started ($left s left, stop $STOP)"; return 7; }
  rm -f $o/failed
  echo "T1970 $L $arm: tree $(cat $W/COMMIT), recipes $rec, job $JOB, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  log=$o/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  ( cd $Q/cwd && PYTHONPATH=$W:$B/ttnn:$B/tools:$B T1970_ARM=$arm T1970_ROOT=$o T1970_DEADLINE=$dl T1970_RECIPES=$rec \
      timeout --foreground -k 10 $((left + 25)) $(pyt $W) --timeout=$((left + 20)) > $log 2>&1 ) &
  PID=$!; wait $PID; r=$?
  [ $STOP = 1 ] && { wait $PID; r=$?; }
  echo "T1970 $L $arm: rc $r, $(grep -c '"row": "clip"' $o/rows.jsonl 2>/dev/null) clip rows, $(($(date +%s) - START)) s, load1 $(cut -d' ' -f1 /proc/loadavg)"
  grep -h '"row": "\(load\|cut\|block\|done\|ended\)"' $o/rows.jsonl 2>/dev/null | cut -c1-330
  if [ -e $o/failed ] || { [ $r != 0 ] && [ ! -e $o/done ] && [ $STOP = 0 ]; }; then
    echo "T1970 $L $arm: FAILED, first error lines and the last 20 lines of $log:"
    grep -n -m 3 -E "Error|FAILED|Traceback|refus" $log | cut -c1-300
    tail -20 $log | cut -c1-300
    return 6
  fi
  [ -e $o/done ] && return 0
  return 7
}
# A label that ends in s (p1s-1) runs the head first and ltx-rt second: it tells the tree from the place in the job.
case "$L" in *s-*) A1=after; T1=$AFTER; A2=before; T2=$BEFORE ;; *) A1=before; T1=$BEFORE; A2=after; T2=$AFTER ;; esac
proc $A1 $T1 $((DL - 240)) euler,lcm; r=$?
[ $r = 0 ] || exit $r
REC=$(grep -h '"row": "block"' $O/$A1/rows.jsonl | sed 's/.*"recipe": "\([a-z]*\)".*/\1/' | sort -u | paste -sd, -)
case "$REC" in euler,lcm|lcm,euler) REC=euler,lcm ;; euler) ;; *) echo "T1970 $L: $A1 finished no block ($REC)"; exit 6 ;; esac
proc $A2 $T2 $DL $REC; r=$?
[ $r = 0 ] || exit $r
touch $O/done
echo "T1970 $L: both arms whole, recipes $REC, $(($(date +%s) - START)) s"
exit 0
