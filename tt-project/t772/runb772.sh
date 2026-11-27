#!/bin/bash
# t772 blx04 broker job, batched: one H3 model load runs every arm, task and seed of its cells that fits
# (test_t772_drive.py in its T772_CELLS mode: the Sol arm switches per request). A rerun resumes after the timed
# gens already kept, also those of run772.sh's one-arm jobs (same folders).
#   runb772.sh <model>:<frames>:<arm>+<arm>...[,<cell>...] [tasks=t2v,fl2v] [seeds=0,1]
# All cells of a job share one model's weights: one of hyperflow, lightx2v, base, or eros8 with eros4. Arms as in
# run772.sh's header. Output: /home/smarton/fasth3/data/t772/out/<model>_f<frames>/<arm>/ (<arm>/box names the box
# of every pass); job logs in out/batch/. Ends itself before 600 s (T772_BUDGET 570).
# Exit 0: pytest passed (arms may be left: the chain reads the done markers and submits it again); else failed.
set -o pipefail
CELLS=${1:?cells}; TASKS=${2:-t2v,fl2v}; SEEDS=${3:-0,1}
R=/home/smarton/fasth3/data/t772; D=/home/smarton/fasth3/tt-metal/tt-project/t772
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t772
T0=$(date +%s); END=$((T0 + ${T772_BUDGET:-570})); MARK=done.${TASKS//,/+}.${SEEDS//,/+}
# 243-frame Sol rows carry quality only with the pre-pass race fix (task #794: commits a182fbb4a6a5 and
# 9142aca30618, Python only, in review as #811): a job with a 243-frame cell swaps the fixed sol_prepass.py in
# for its run and puts the tree's own back when it ends; a job killed before that is healed by the next one.
PRE=$W/models/tt_dit/models/transformers/minimax_h3/sol_prepass.py; FIX=$R/fix794/sol_prepass.py; SAVED=$R/fix794/saved.sol_prepass.py
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t772_drive.py
unfix() { [ ! -e $SAVED ] || { cp $SAVED $PRE && rm -f $SAVED; }; }
unfix
# the tree must still hold the code the build and the earlier arms ran (notes commits may move HEAD)
want=$(cat $D/COMMIT.t772); have=$(git -C $W rev-parse HEAD)
git -C $W diff --quiet $want -- models ttnn tt_metal || { echo "[t772] tree code differs from $want (HEAD $have)"; exit 3; }
FAM=
for cell in ${CELLS//,/ }; do m=${cell%%:*}; case $m in eros8|eros4) m=eros;; hyperflow|lightx2v|base) ;; *) echo "[t772] bad model in $cell"; exit 3;; esac
  [ -z "$FAM" ] || [ "$FAM" = $m ] || { echo "[t772] $CELLS mixes models with different weights"; exit 3; }; FAM=$m; done
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT \
  MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS T772_MODEL T772_ARM T772_FRAMES T772_OUT
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache/all MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
NEED="$W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $R/key_first.png $R/key_last.png"
case $FAM in
  eros) export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
    export H3_TRANSFORMER_LAYOUT=comfy_pruned; NEED="$NEED $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok";;
  hyperflow) NEED="$NEED /home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors";;
  lightx2v) NEED="$NEED /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors";;
esac
for f in $NEED; do [ -r $f ] || { echo "[t772] missing $f"; exit 3; }; done
arms_left() {
  local cell model frames arms arm n=0
  for cell in ${CELLS//,/ }; do IFS=: read -r model frames arms <<<"$cell"
    for arm in ${arms//+/ }; do [ -e $R/out/${model}_f$frames/$arm/$MARK ] || n=$((n + 1)); done; done
  echo $n
}
gens() { local cell n=0 f; for cell in ${CELLS//,/ }; do IFS=: read -r model frames arms <<<"$cell"
  for f in $R/out/${model}_f$frames/*/results.jsonl; do [ -f "$f" ] && n=$((n + $(wc -l < "$f"))); done; done; echo $n; }
[ "$(arms_left)" != 0 ] || { echo "[t772] every arm is done already"; echo "T772_EXIT=0"; exit 0; }
OUT=$R/out/batch; mkdir -p $OUT/home $R/tmp $TT_METAL_CACHE; cd $OUT || exit 3
export HOME=$OUT/home T772_CELLS=$CELLS T772_ROOT=$R/out T772_TASKS=$TASKS T772_SEEDS=$SEEDS T772_KEYS=$R
export T772_DEADLINE=$((END - 40)) T772_BOX="blx04"
trap 'rm -f $DRV; unfix' EXIT
case ",$CELLS" in *:243:*) [ -r $FIX ] || { echo "[t772] no $FIX"; exit 3; }
  cp $PRE $SAVED && cp $FIX $PRE || exit 3; export T772_BOX="blx04 fix794";; esac
cp $D/test_t772_drive.py $DRV
g0=$(gens); left=$((END - $(date +%s)))
echo "[t772] cells=$CELLS tasks=$TASKS seeds=$SEEDS host=$(hostname) commit=$have $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T772|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t772 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
todo=$(arms_left); g1=$(gens)
echo "[t772] $CELLS rc=$prc passed=$ok gens $g0 -> $g1 arms left: $todo" | tee -a run.log
# a passed pytest with arms left is a clean end (out of time): the chain reads the done markers and submits again
if [ $ok = 1 ]; then echo "T772_EXIT=0"; exit 0; fi
echo "T772_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T772_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
