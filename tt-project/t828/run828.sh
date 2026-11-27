#!/bin/bash
# t828 blx04 broker job, batched (from t807's run807.sh and t772's runb772.sh): one model load runs dense and the
# Sol arms of its cells, every cell that fits (test_t828_drive.py: the Sol arm switches per request). A rerun
# resumes after the timed gens kept.
#   run828.sh <v1|hf> <model>:<frames>:<arm>+<arm>...:<task>+<task>[,<cell>...] [seeds=0,1]
# v1: 10Eros-Max v1.0 Turbo as sulphur serves it (/home/sulphur/models/v1/v1t.safetensors, read in place).
# hf: base H3 + the HyperFlow 8-step LoRA (shifts 12 and 3), as #772 ran it.
# Python comes from worktrees/t828 (at COMMIT.t828 = tag t807-run-tree: 60a701ca + the pre-pass fix of #794); the
# binaries from #772's built tree, whose ttnn and tt_metal equal that commit: no new build. Kernel cache: #772's.
# Converted weights: /home/smarton/fasth3/data/t828/dit_cache (links to #807's and #772's entries; no conversion).
# Output: /home/smarton/fasth3/data/t828/out/<ckpt>/<model>_f<frames>/<arm>/; job logs in out/<ckpt>/batch/.
# Ends itself before 600 s (T828_BUDGET 570). Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: pytest passed (arms may be left: the chain reads the done markers and submits it again); else failed.
set -o pipefail
CK=${1:?ckpt}; CELLS=${2:?cells}; SEEDS=${3:-0,1}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t828; C=/home/smarton/fasth3/data/t772; D=$P/t828
W=$P/worktrees/t828; B=$P/worktrees/t772
T0=$(date +%s); END=$((T0 + ${T828_BUDGET:-570}))
want=$(cat $D/COMMIT.t828)
git -C $W diff --quiet $want -- models || { echo "[t828] models in $W differ from $want"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t828] ttnn or tt_metal in $B differ from $want"; exit 3; }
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
E=$R/dit_cache/minimax-h3
case $CK in
  v1) export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned; FAM=eros8
    LEAF=$E/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
    NEED="$H3_TRANSFORMER_FILE";;
  hf) FAM=hyperflow
    LEAF=$E/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/TP4_0_SP8_1_mesh4x8_bf16
    NEED="/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors";;
  *) echo "[t828] bad checkpoint $CK"; exit 3;; esac
NEED="$NEED $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $LEAF/cache_dict.json"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/vision_tower $R/keys/key_first.png $R/keys/key_last.png"
for f in $NEED; do [ -r $f ] || { echo "[t828] missing $f"; exit 3; }; done
for cell in ${CELLS//,/ }; do [ "${cell%%:*}" = $FAM ] || { echo "[t828] bad model in $cell for $CK"; exit 3; }; done
arms_left() {
  local cell model frames arms tasks arm n=0
  for cell in ${CELLS//,/ }; do IFS=: read -r model frames arms tasks <<<"$cell"
    for arm in ${arms//+/ }; do [ -e $R/out/$CK/${model}_f$frames/$arm/done.$tasks.${SEEDS//,/+} ] || n=$((n + 1)); done; done
  echo $n
}
gens() { local cell model frames arms tasks n=0 f; for cell in ${CELLS//,/ }; do IFS=: read -r model frames arms tasks <<<"$cell"
  for f in $R/out/$CK/${model}_f$frames/*/results.jsonl; do [ -f "$f" ] && n=$((n + $(wc -l < "$f"))); done; done; echo $n; }
[ "$(arms_left)" != 0 ] || { echo "[t828] every arm is done already"; echo "T828_EXIT=0"; exit 0; }
OUT=$R/out/$CK/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T828_CELLS=$CELLS T828_ROOT=$R/out/$CK T828_SEEDS=$SEEDS T828_KEYS=$R/keys
export T828_DEADLINE=$((END - 40)) T828_BOX="blx04" T828_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t828_drive.py
cp $D/test_t828_drive.py $DRV; trap 'rm -f $DRV' EXIT
g0=$(gens); left=$((END - $(date +%s)))
echo "[t828] ckpt=$CK cells=$CELLS seeds=$SEEDS job=$T828_JOB host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T828|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t828 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
todo=$(arms_left); g1=$(gens)
echo "[t828] $CK $CELLS rc=$prc passed=$ok gens $g0 -> $g1 arms left: $todo" | tee -a run.log
# a passed pytest with arms left is a clean end (out of time): the chain reads the done markers and submits again
if [ $ok = 1 ]; then echo "T828_EXIT=0"; exit 0; fi
echo "T828_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T828_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
