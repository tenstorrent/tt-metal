#!/bin/bash
# t807 blx04 broker job, batched (from t772's runb772.sh): one 10Eros-Max load runs every arm and seed of its cells
# that fits (test_t807_drive.py: the Sol arm switches per request). A rerun resumes after the timed gens kept.
#   run807.sh <b7|v1> <model>:<frames>:<arm>+<arm>...[,<cell>...] [seeds=0,1,2,3,4]
# b7: the beta7 file #772 measures (10Eros_Max_h3_8stepTURBO_beta7_fix1). v1: v1.0 Turbo as sulphur serves it
# (/home/sulphur/models/v1/v1t.safetensors, read in place; sha256 204b9a5d..., checked by this task).
# Models eros8 (8 forwards) and eros4 (4 forwards); arms in the driver's header.
# Python comes from worktrees/t807 (at COMMIT.t807, the code #772 runs); the binaries from #772's built tree, whose
# ttnn and tt_metal equal that commit: no new build. Kernel cache: #772's (same binaries, as #790 and #793 use it).
# Converted weights: /home/smarton/fasth3/data/t807/dit_cache (links to #772's entries; v1.0 as a reflink copy of
# sulphur's cache entry, no conversion on the device).
# Output: /home/smarton/fasth3/data/t807/out/<ckpt>/<model>_f<frames>/<arm>/; job logs in out/<ckpt>/batch/.
# Ends itself before 600 s (T807_BUDGET 570). Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: pytest passed (arms may be left: the chain reads the done markers and submits it again); else failed.
set -o pipefail
CK=${1:?ckpt}; CELLS=${2:?cells}; SEEDS=${3:-0,1,2,3,4}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t807; C=/home/smarton/fasth3/data/t772; D=$P/t807
W=$P/worktrees/t807; B=$P/worktrees/t772
T0=$(date +%s); END=$((T0 + ${T807_BUDGET:-570})); MARK=done.${SEEDS//,/+}
want=$(cat $D/COMMIT.t807)
git -C $W diff --quiet $want -- models || { echo "[t807] models in $W differ from $want"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t807] ttnn or tt_metal in $B differ from $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$C/jit
unset H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT \
  MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
case $CK in
  b7) export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors;;
  v1) export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors;;
  *) echo "[t807] bad checkpoint $CK"; exit 3;; esac
export H3_TRANSFORMER_LAYOUT=comfy_pruned
LEAF=$R/dit_cache/minimax-h3/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
NEED="$B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE $LEAF/cache_dict.json"
NEED="$NEED $R/dit_cache/minimax-h3/text_encoder $R/dit_cache/minimax-h3/vae_decoder_t7_h16_w16_pxdenorm"
for f in $NEED; do [ -r $f ] || { echo "[t807] missing $f"; exit 3; }; done
for cell in ${CELLS//,/ }; do case ${cell%%:*} in eros8|eros4) ;; *) echo "[t807] bad model in $cell"; exit 3;; esac; done
arms_left() {
  local cell model frames arms arm n=0
  for cell in ${CELLS//,/ }; do IFS=: read -r model frames arms <<<"$cell"
    for arm in ${arms//+/ }; do [ -e $R/out/$CK/${model}_f$frames/$arm/$MARK ] || n=$((n + 1)); done; done
  echo $n
}
gens() { local cell n=0 f; for cell in ${CELLS//,/ }; do IFS=: read -r model frames arms <<<"$cell"
  for f in $R/out/$CK/${model}_f$frames/*/results.jsonl; do [ -f "$f" ] && n=$((n + $(wc -l < "$f"))); done; done; echo $n; }
[ "$(arms_left)" != 0 ] || { echo "[t807] every arm is done already"; echo "T807_EXIT=0"; exit 0; }
OUT=$R/out/$CK/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T807_CELLS=$CELLS T807_ROOT=$R/out/$CK T807_SEEDS=$SEEDS T807_CKPT=$CK
export T807_DEADLINE=$((END - 40)) T807_BOX="blx04"
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t807_drive.py
cp $D/test_t807_drive.py $DRV; trap 'rm -f $DRV' EXIT
g0=$(gens); left=$((END - $(date +%s)))
echo "[t807] ckpt=$CK cells=$CELLS seeds=$SEEDS host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T807|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t807 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
todo=$(arms_left); g1=$(gens)
echo "[t807] $CK $CELLS rc=$prc passed=$ok gens $g0 -> $g1 arms left: $todo" | tee -a run.log
# a passed pytest with arms left is a clean end (out of time): the chain reads the done markers and submits again
if [ $ok = 1 ]; then echo "T807_EXIT=0"; exit 0; fi
echo "T807_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T807_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
