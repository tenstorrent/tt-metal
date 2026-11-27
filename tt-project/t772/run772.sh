#!/bin/bash
# t772 blx04 broker job: one H3 model, one Sol-Attn arm, one clip length (test_t772_drive.py).
#   run772.sh <eros8|eros4|hyperflow|lightx2v|base> <arm> <frames> [tasks=t2v,fl2v] [seeds=0,1]
# arms: dense | hf    HyperFlow's published recipe: 2 dense steps, 2 dense layers, tau 1, no sinks
#             | hf1   hf with 1 dense step          | d1  1 dense step, 2 dense layers, sinks (the hookup's default)
#             | d2    2 dense steps, 2 layers, sinks | all Sol on every step and layer, sinks
#             | tau05 d1 at tau 0.5                 | nv10 10 dense steps, 2 layers, no sinks (50-step H3)
# Output: /home/smarton/fasth3/data/t772/out/<model>_f<frames>/<arm>/ (results.jsonl, <task>_s<seed>.mp4 and .npy,
# done.<tasks>.<seeds>). A rerun resumes: timed gens already in results.jsonl are skipped. Ends itself before 600 s (T772_BUDGET 570).
set -o pipefail
MODEL=${1:?model}; ARM=${2:?arm}; FRAMES=${3:?frames}; TASKS=${4:-t2v,fl2v}; SEEDS=${5:-0,1}
R=/home/smarton/fasth3/data/t772; D=/home/smarton/fasth3/tt-metal/tt-project/t772
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t772
T0=$(date +%s); END=$((T0 + ${T772_BUDGET:-570}))
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 93 ] || { echo "[t772] /home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 800 ] || { echo "[t772] ~/fasth3/data ${gb}G"; exit 5; }
# the tree must still hold the code the build and the earlier arms ran (notes commits may move HEAD)
want=$(cat $D/COMMIT.t772); have=$(git -C $W rev-parse HEAD)
git -C $W diff --quiet $want -- models ttnn tt_metal || { echo "[t772] tree code differs from $want (HEAD $have)"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT \
  MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache/all MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
NEED="$W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $R/key_first.png $R/key_last.png"
case $MODEL in
  eros8|eros4) export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
    export H3_TRANSFORMER_LAYOUT=comfy_pruned; NEED="$NEED $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok";;
  hyperflow) NEED="$NEED /home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors";;
  lightx2v) NEED="$NEED /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors";;
  base) ;;
  *) echo "[t772] bad model $MODEL"; exit 3;; esac
sol() { export H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=$1 H3_SOL_DENSE_LAYERS=$2 H3_SOL_TAU=$3 H3_SOL_SINKS=$4; }
case ${ARM%%.r*} in  # <arm>.rN: a repeat of <arm> in its own folder (run-to-run noise floor)
  dense) ;;
  hf) sol 2 2 1.0 0;; hf1) sol 1 2 1.0 0;; d1) sol 1 2 1.0 1;; d2) sol 2 2 1.0 1;; all) sol 0 0 1.0 1;;
  tau05) sol 1 2 0.5 1;; nv10) sol 10 2 1.0 0;;
  *) echo "[t772] bad arm $ARM"; exit 3;; esac
for f in $NEED; do [ -r $f ] || { echo "[t772] missing $f"; exit 3; }; done
OUT=$R/out/${MODEL}_f$FRAMES/$ARM; mkdir -p $OUT/home $R/tmp $TT_METAL_CACHE; cd $OUT || exit 3
export HOME=$OUT/home T772_OUT=$OUT T772_MODEL=$MODEL T772_ARM=$ARM T772_FRAMES=$FRAMES T772_TASKS=$TASKS T772_SEEDS=$SEEDS
export T772_KEYS=$R T772_DEADLINE=$((END - 40))
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t772_drive.py
cp $D/test_t772_drive.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t772] model=$MODEL arm=$ARM frames=$FRAMES tasks=$TASKS seeds=$SEEDS host=$(hostname) commit=$have $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T772|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t772 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
echo "[t772] $MODEL $ARM f$FRAMES rc=$prc done=$([ -e done.${TASKS//,/+}.${SEEDS//,/+} ] && echo 1 || echo 0) gens=$(cat results.jsonl 2>/dev/null | wc -l)" | tee -a run.log
if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log; then echo "T772_EXIT=0"; exit 0; fi
echo "[t772] $MODEL $ARM f$FRAMES did not pass" | tee -a run.log; echo "T772_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
