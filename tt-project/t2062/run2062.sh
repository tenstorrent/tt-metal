#!/bin/bash
# Task 2062, body of one blx04 broker job: bash run2062.sh <budget s> <job>-<try> [check]
# ErosMax fast (v1t), the first + last 10 s clip, 1344x768: the web default 8 + 3 LCM, fast 3 + 1 as served and the
# recipes 4 + 1, 5 + 1 and 3 + 1 Euler with the colour step and the second-pass sound, on the tree of $W/COMMIT (the serve line's 0f426385c2fe, build 91b739f8f40b). The env block below is serving's worker env (dense
# attention, to_qkv hifi2, SDPA and FF-up lofi, balanced pins, tile overlap 32); drive2062.py's cells send the rest per
# request. A job runs one process per part of its cells (drive2062.py JOBS): part h with to_qkv hifi2 as served,
# part l with MINIMAX_H3_QKV_MM_FIDELITY=lofi (the fidelity is read when the model is built). Rows go to
# out/<job>/rows.jsonl, the folder every try of the job shares: a cell with a done-<cell> file there is skipped, so a
# job that ends with 7 is sent again as <job>-<next try>.
# `check` only collects the test (imports the tree; opens no device). `python drive2062.py plan` prints the jobs.
# The weights, DiT cache and inputs are task 1994's run1994.sh (task 1946's).
# Exit: 0 done, 7 stopped or out of time (send again), 6 failed, 3 a file is missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label <job>-<try>}; CHECK=${3:--}
Q=/home/smarton/fasth3/data/t2062; T=/home/smarton/fasth3/data/t1942; B=/home/smarton/fasth3/data/builds/91b739f8f40b
DRV=$Q/job/drive2062.py; W=${T2062_TREE:-/home/smarton/fasth3/data/t2055/tree-0f426385c2fe}
IN=/home/smarton/fasth3/data/t1912/in; V=/home/sulphur/models/v1
LEAF=$T/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T2062: budget $BUDGET is outside 150..570"; exit 2; }
J=${L%-*}
case "$J" in j[1-3]) ;; *) echo "T2062: label $L is not <j1..j3>-<try>"; exit 2 ;; esac
[ "$J" != "$L" ] || { echo "T2062: label $L is not <j1..j3>-<try>"; exit 2; }
for f in $DRV $Q/job/b10_2062.py $Q/job/fasth3_ab.py $W/COMMIT $W/pytest.ini $B/build_Release/lib $IN/home.png $IN/prompt.txt $V/v1t.safetensors \
    $V/upscaler.safetensors $LEAF/proj_in.weight.tensorbin $T/dit_cache/minimax-h3/text_encoder $T/job/unset.inc; do
  [ -e $f ] || { echo "T2062: missing $f"; exit 3; }
done
O=$Q/out/$J
mkdir -p $Q/cwd $Q/tmp $O
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T2062: $Q/cwd holds a tree"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $T/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=$T/dit_cache H3_TRANSFORMER_FILE=$V/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
export MINIMAX_H3_LOWRES_UPSCALER=$V/upscaler.safetensors H3_SOL_ATTN=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}; DL=$((START + BUDGET - 30))
export PYTHONPATH=$W:$B/ttnn:$B/tools:$B T2062_IN=$IN T2062_ROOT=$O T2062_DEADLINE=$DL T2062_JOB=$J T2062_LABEL=$L T2062_EXPORT=${T2062_EXPORT:-1}
# jobs j2 and j3 (10 requests at once a recipe) run through the batch runner, which imports the driver beside it
TEST=$DRV; KT=test_t2062; case $J in j2|j3) TEST=$Q/job/b10_2062.py; KT=test_b10 ;; esac
PYT="python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $TEST -k $KT"
if [ "$CHECK" = check ]; then cd $Q/cwd && T2062_ROOT=$O/check exec $PYT --collect-only -q; fi
[ -e $O/done ] && { echo "T2062 $L: done already"; exit 0; }
STOP=0
trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
rm -f $O/stop $O/failed
# this try's rows are the ones after the $N0 rows the earlier tries left
N0=0; [ -e $O/rows.jsonl ] && N0=$(wc -l < $O/rows.jsonl)
new() { tail -n +$((N0 + 1)) $O/rows.jsonl 2>/dev/null; }
PARTS=$(T2062_ROOT=$O python $DRV parts $J) || { echo "T2062 $L: the drive names no parts"; exit 3; }
CLK=$(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ')
echo "T2062 $L: tree $(cat $W/COMMIT), job $JOB, parts '$PARTS', $((DL - $(date +%s))) s, cells done $(ls $O | grep -c '^done-'), chip clock min max $CLK, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
r=0; RUNLOG=/dev/null
for P in $PARTS; do
  left=$((DL - $(date +%s)))
  [ $left -ge 150 ] || { echo "T2062 $L: part $P not started with $left s left"; break; }
  case $P in h) F=hifi2 ;; l) F=lofi ;; *) echo "T2062 $L: part $P?"; exit 2 ;; esac
  RUNLOG=$O/run-$L-$P-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  ( cd $Q/cwd && MINIMAX_H3_QKV_MM_FIDELITY=$F T2062_PART=$P timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; r=$?
  [ $STOP = 1 ] && { wait $PID; r=$?; }
  echo "T2062 $L: part $P (to_qkv $F) pytest rc $r, clip rows so far $(new | grep -c '"row": "clip"'), log $RUNLOG, $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  { [ $r = 0 ] && [ $STOP = 0 ] && [ "$(new | grep -c '"row": "cut"')" = 0 ] && [ ! -e $O/failed ]; } || break
done
echo "T2062 $L: clip rows $(new | grep -c '"row": "clip"'), cells done $(ls $O | grep -c '^done-'), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
new | grep '"row": "\(load\|cell\|cut\|done\)"' | cut -c1-300
CUT=$(new | grep -c '"row": "cut"')
if [ -e $O/done ]; then exit 0; fi
if [ -e $O/failed ] || { [ $r != 0 ] && [ "$CUT" = 0 ]; }; then
  echo "T2062 $L: failed. First error lines:"; grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  echo "T2062 $L: last 20 log lines:"; tail -20 $RUNLOG | cut -c1-300
  exit 6
fi
exit 7
