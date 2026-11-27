#!/bin/bash
# t793 blx04 broker job, batched: one H3 model loaded once runs every cell that fits, both arms of a cell
# interleaved in the same process (test_t793_alt.py: a b, b a, a b; an untimed eager gen at each arm switch).
#   run793alt.sh <eros4|eros8|hyperflow|lightx2v|base> <cells> [cycles=3] [min_cycles=cycles] [switch_steps=0]
# cells: <frames>:<t2v|fl2v>:<arm>+<arm>,...   arms: dense | sol (H3_SOL_ATTN=1 alone) | solall (no dense forward)
# min_cycles: a cell that runs out of time counts from this many whole cycles (the 50-step model cannot fit three
# cycles into one job of 600 s); switch_steps: steps of the untimed switch gens, 0 = the model's own count.
# Tree and caches are #772's (worktrees/t772 at COMMIT.t793, its kernel and converted-weight caches): no new build.
# Output: /home/smarton/fasth3/data/t793/out_alt/<model>_f<frames>_<task>/<arm>+<arm>/ (results.jsonl, done, one mp4);
# job logs in out_alt/logs/. A rerun skips cells with a done file and starts an unfinished cell again.
# Ends itself before 600 s (T793_BUDGET 570). Exit 0: every cell done; 7: out of time, progress kept; else failed.
set -o pipefail
MODEL=${1:?model}; CELLS=${2:?cells}; CYCLES=${3:-3}; MINC=${4:-$CYCLES}; SWST=${5:-0}
R=/home/smarton/fasth3/data/t793; C=/home/smarton/fasth3/data/t772; D=/home/smarton/fasth3/tt-metal/tt-project/t793
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t772; O=$R/out_alt
T0=$(date +%s); END=$((T0 + ${T793_BUDGET:-570}))
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 93 ] || { echo "[t793] /home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 800 ] || { echo "[t793] ~/fasth3/data ${gb}G"; exit 5; }
# the tree must hold the code #772's build and arms ran (its notes commits may move HEAD)
want=$(cat $D/COMMIT.t793); have=$(git -C $W rev-parse HEAD) || { echo "[t793] no tree at $W"; exit 3; }
git -C $W diff --quiet $want -- models ttnn tt_metal || { echo "[t793] tree code differs from $want (HEAD $have)"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$C/jit
unset H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT \
  MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$C/dit_cache/all MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
NEED="$W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $C/key_first.png $C/key_last.png $D/test_t793_alt.py"
case $MODEL in
  eros8|eros4) export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
    export H3_TRANSFORMER_LAYOUT=comfy_pruned; NEED="$NEED $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok";;
  hyperflow) NEED="$NEED /home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors";;
  lightx2v) NEED="$NEED /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors";;
  base) ;;
  *) echo "[t793] bad model $MODEL"; exit 3;; esac
cell_dir() { local frames task arms; IFS=: read -r frames task arms <<<"$1"; echo $O/${MODEL}_f${frames}_$task/$arms; }
for c in ${CELLS//,/ }; do case $c in [0-9]*:t2v:*+*|[0-9]*:fl2v:*+*) ;; *) echo "[t793] bad cell $c"; exit 3;; esac; done
for f in $NEED; do [ -r $f ] || { echo "[t793] missing $f"; exit 3; }; done
cells_left() { local c n=0; for c in ${CELLS//,/ }; do [ -e $(cell_dir $c)/done ] || n=$((n + 1)); done; echo $n; }
gens() { local c n=0 f; for c in ${CELLS//,/ }; do f=$(cell_dir $c)/results.jsonl; [ -f $f ] && n=$((n + $(wc -l < $f))); done; echo $n; }
mkdir -p $R/tmp $TT_METAL_CACHE $O/logs $O/home
[ "$(cells_left)" != 0 ] || { echo "[t793] every cell is done already"; echo "T793_EXIT=0"; exit 0; }
JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}; LOG=$O/logs/run.$MODEL.${JOB:-nojob}.$T0.log
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t793_alt.py
cp $D/test_t793_alt.py $DRV; trap 'rm -f $DRV' EXIT
c0=$(cells_left); g0=$(gens); left=$((END - $(date +%s)))
cd $O || exit 3
echo "[t793] model=$MODEL cells=$CELLS cycles=$CYCLES min_cycles=$MINC switch_steps=$SWST host=$(hostname) job=$JOB commit=$have code=$want $(date -u '+%F %T') UTC, $left s" | tee $LOG
( export HOME=$O/home T793_ROOT=$O T793_MODEL=$MODEL T793_CELLS=$CELLS T793_CYCLES=$CYCLES T793_MIN_CYCLES=$MINC \
    T793_SWITCH_STEPS=$SWST T793_KEYS=$C T793_DEADLINE=$((END - 40)) T793_BOX="blx04:$(hostname -s) job=$JOB"
  env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T793|PYTHONPATH)' | sort >> $LOG
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 15)) "$DRV" -k test_t793_alt 2>&1 | tee -a $LOG; exit ${PIPESTATUS[0]} ); prc=$?
c1=$(cells_left); g1=$(gens)
echo "[t793] $MODEL pytest rc=$prc, cells left $c0 -> $c1, gens $g0 -> $g1, job_s=$(($(date +%s) - T0))" | tee -a $LOG
if [ "$c1" = 0 ] && [ "$prc" = 0 ]; then echo "T793_EXIT=0"; exit 0; fi
if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" $LOG; then echo "[t793] out of time, progress kept" | tee -a $LOG; echo "T793_EXIT=7"; exit 7; fi
# a slow first run on cold kernel caches ends in pytest's timeout: the compiled kernels stay, a rerun goes on
if [ $(($(date +%s) - T0)) -ge 150 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' $LOG; }; then
  echo "[t793] timed out after a long run, caches kept" | tee -a $LOG; echo "T793_EXIT=7"; exit 7; fi
echo "[t793] $MODEL did not pass" | tee -a $LOG; RC=${prc/#0/6}; echo "T793_EXIT=$RC"; exit $RC
