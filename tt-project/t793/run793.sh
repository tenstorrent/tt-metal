#!/bin/bash
# t793 blx04 broker job: one H3 model, one clip length, one request shape, one or two arms (test_t793_drive.py),
# each arm in its own process, both in the same job so a dense row and its Sol row share the box state.
#   run793.sh <eros4|eros8|hyperflow|lightx2v|base> <frames> <t2v|fl2v> <arms: dense,sol> [reps=3]
# arms: dense | sol  H3_SOL_ATTN=1 alone, the hookup's defaults (1 dense step, 2 dense layers, tau 1, sinks)
#             | hf1  HyperFlow's recipe on 4 forwards: 1 dense step, 2 dense layers, tau 1, no sinks
# Tree and caches are #772's (worktrees/t772 at COMMIT.t793, its kernel and converted-weight caches): no new build.
# Output: /home/smarton/fasth3/data/t793/out/<model>_f<frames>_<task>/<arm>/ (results.jsonl, run.log, done.r<reps>).
# A rerun resumes: arms with a done marker and timed reps already in results.jsonl are skipped.
# Ends itself before 600 s (T793_BUDGET 570). Exit 0: every arm done; 7: out of time, progress kept; else failed.
set -o pipefail
MODEL=${1:?model}; FRAMES=${2:?frames}; TASK=${3:?task}; ARMS=${4:-dense,sol}; REPS=${5:-3}
R=/home/smarton/fasth3/data/t793; C=/home/smarton/fasth3/data/t772; D=/home/smarton/fasth3/tt-metal/tt-project/t793
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t772
T0=$(date +%s); END=$((T0 + ${T793_BUDGET:-570}))
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { echo "[t793] /home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { echo "[t793] ~/fasth3/data ${gb}G"; exit 5; }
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
NEED="$W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $C/key_first.png $C/key_last.png"
case $MODEL in
  eros8|eros4) export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
    export H3_TRANSFORMER_LAYOUT=comfy_pruned; NEED="$NEED $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok";;
  hyperflow) NEED="$NEED /home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors";;
  lightx2v) NEED="$NEED /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors";;
  base) ;;
  *) echo "[t793] bad model $MODEL"; exit 3;; esac
case $TASK in t2v|fl2v) ;; *) echo "[t793] bad task $TASK"; exit 3;; esac
for a in ${ARMS//,/ }; do case $a in dense|sol|hf1) ;; *) echo "[t793] bad arm $a"; exit 3;; esac; done
for f in $NEED; do [ -r $f ] || { echo "[t793] missing $f"; exit 3; }; done
mkdir -p $R/tmp $TT_METAL_CACHE
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t793_drive.py
cp $D/test_t793_drive.py $DRV; trap 'rm -f $DRV' EXIT
RC=0
for ARM in ${ARMS//,/ }; do
  OUT=$R/out/${MODEL}_f${FRAMES}_$TASK/$ARM; mkdir -p $OUT/home; cd $OUT || exit 3
  [ -e done.r$REPS ] && { echo "[t793] $MODEL f$FRAMES $TASK $ARM: already done"; continue; }
  left=$((END - $(date +%s)))
  [ $left -ge ${T793_MIN_ARM:-180} ] || { echo "[t793] $MODEL f$FRAMES $TASK $ARM: ${left} s left, not started (a rerun resumes)"; RC=7; break; }
  unset H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS
  case $ARM in sol) export H3_SOL_ATTN=1;; hf1) export H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=1 H3_SOL_DENSE_LAYERS=2 H3_SOL_TAU=1.0 H3_SOL_SINKS=0;; esac
  A0=$(date +%s)
  echo "[t793] model=$MODEL arm=$ARM frames=$FRAMES task=$TASK reps=$REPS host=$(hostname) commit=$have code=$want $(date -u '+%F %T') UTC" | tee -a run.log
  ( export HOME=$OUT/home T793_OUT=$OUT T793_MODEL=$MODEL T793_ARM=$ARM T793_FRAMES=$FRAMES T793_TASK=$TASK T793_REPS=$REPS \
      T793_KEYS=$C T793_DEADLINE=$((END - 40))
    env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T793|PYTHONPATH)' | sort >> run.log
    timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
      --timeout=$((left - 15)) "$DRV" -k test_t793 2>&1 | tee run.last.log; exit ${PIPESTATUS[0]} ); prc=$?
  cat run.last.log >> run.log
  echo "[t793] $MODEL f$FRAMES $TASK $ARM rc=$prc done=$([ -e done.r$REPS ] && echo 1 || echo 0) gens=$(cat results.jsonl 2>/dev/null | wc -l) arm_s=$(($(date +%s) - A0))" | tee -a run.log
  [ -e done.r$REPS ] && [ "$prc" = 0 ] && continue
  if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log; then RC=7; echo "[t793] $ARM: out of time, progress kept" | tee -a run.log; break; fi
  # a slow first run on cold kernel caches ends in pytest's timeout: the compiled kernels stay, a rerun goes on
  if [ $(($(date +%s) - A0)) -ge 150 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' run.last.log; }; then RC=7; echo "[t793] $ARM: timed out after a long run, caches kept" | tee -a run.log; break; fi
  echo "[t793] $MODEL f$FRAMES $TASK $ARM did not pass" | tee -a run.log; RC=${prc/#0/6}; break
done
echo "T793_EXIT=$RC"; exit $RC
