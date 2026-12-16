#!/bin/bash
# Task 1971, body of one blx04 broker job: bash run1971.sh <budget s> <job>-<try> [check]
# ErosMax fast (v1t), 1344x768, on the tree of $W/COMMIT (ltx-rt's tip, build 91b739f8f40b: the tip changes only
# models/). One process runs the cells of drive1971.py's job <job> (j1..j5): each LCM cell as MINIMAX_H3_LCM_DEVICE_STEP
# off then on, same pictures and noise. Rows go to out/<job>/rows.jsonl, the folder every try of the job shares: a
# cell with a done-<cell> file there is skipped, so a job that ends with 7 is sent again as <job>-<next try>.
# `check` only collects the test (imports the tree; opens no device). `python drive1971.py plan` prints the jobs.
# The env block, weights, DiT cache and inputs are task 1965's run1965.sh (task 1946's).
# To reuse for another cut: export its tree to data/t1971/tree-<sha> and pass it as T1971_TREE.
# Exit: 0 done, 7 stopped or out of time (send again), 6 failed, 3 a file is missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label <job>-<try>}; CHECK=${3:--}
Q=/home/smarton/fasth3/data/t1971; T=/home/smarton/fasth3/data/t1942; B=/home/smarton/fasth3/data/builds/91b739f8f40b
DRV=$Q/job/drive1971.py; W=${T1971_TREE:-$Q/tree-02551066d492}
IN=/home/smarton/fasth3/data/t1912/in; V=/home/sulphur/models/v1
LEAF=$T/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T1971: budget $BUDGET is outside 150..570"; exit 2; }
J=${L%-*}
case "$J" in j[1-9]|j1[0-9]) ;; *) echo "T1971: label $L is not <j1..j19>-<try>"; exit 2 ;; esac
[ "$J" != "$L" ] || { echo "T1971: label $L is not <j1..j19>-<try>"; exit 2; }
# j17, j18 and j19 (the sound rows again) run on the head with task 1990's second-pass sound for 8 + 3 and 4 + 3
case "$J" in j17|j18|j19) W=${T1971_TREE:-$Q/tree-8f14ca6224ce} ;; esac
for f in $DRV $Q/job/fasth3_ab.py $W/COMMIT $W/pytest.ini $B/build_Release/lib $IN/home.png $IN/prompt.txt $V/v1t.safetensors \
    $V/upscaler.safetensors $LEAF/proj_in.weight.tensorbin $T/dit_cache/minimax-h3/text_encoder $T/job/unset.inc; do
  [ -e $f ] || { echo "T1971: missing $f"; exit 3; }
done
O=$Q/out/$J
mkdir -p $Q/cwd $Q/tmp $O
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1971: $Q/cwd holds a tree"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $T/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=$T/dit_cache H3_TRANSFORMER_FILE=$V/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
export MINIMAX_H3_LOWRES_UPSCALER=$V/upscaler.safetensors H3_SOL_ATTN=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}; DL=$((START + BUDGET - 30))
export PYTHONPATH=$W:$B/ttnn:$B/tools:$B T1971_IN=$IN T1971_ROOT=$O T1971_DEADLINE=$DL T1971_JOB=$J T1971_LABEL=$L T1971_EXPORT=${T1971_EXPORT:-1}
PYT="python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1971"
if [ "$CHECK" = check ]; then cd $Q/cwd && T1971_ROOT=$O/check exec $PYT --collect-only -q; fi
[ -e $O/done ] && { echo "T1971 $L: done already"; exit 0; }
STOP=0
trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
rm -f $O/stop $O/failed
# this try's rows are the ones after the $N0 rows the earlier tries left
N0=0; [ -e $O/rows.jsonl ] && N0=$(wc -l < $O/rows.jsonl)
left=$((DL - $(date +%s)))
echo "T1971 $L: tree $(cat $W/COMMIT), job $JOB, $left s, cells done $(ls $O | grep -c '^done-'), load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
RUNLOG=$O/run-$L-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; r=$?
[ $STOP = 1 ] && { wait $PID; r=$?; }
new() { tail -n +$((N0 + 1)) $O/rows.jsonl 2>/dev/null; }
echo "T1971 $L: pytest rc $r, clip rows $(new | grep -c '"row": "clip"'), cells done $(ls $O | grep -c '^done-'), log $RUNLOG, $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
new | grep '"row": "\(load\|cell\|cut\|done\)"' | cut -c1-300
CUT=$(new | grep -c '"row": "cut"')
if [ -e $O/done ]; then exit 0; fi
if [ -e $O/failed ] || { [ $r != 0 ] && [ "$CUT" = 0 ]; }; then
  echo "T1971 $L: failed. First error lines:"; grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  echo "T1971 $L: last 20 log lines:"; tail -20 $RUNLOG | cut -c1-300
  exit 6
fi
exit 7
