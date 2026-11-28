#!/bin/bash
# t880 blx04 broker job, the smoke of the default (from run880.sh): one model load, 10Eros-Max v1.0 Turbo as sulphur
# serves it (/home/sulphur/models/v1/v1t.safetensors, read in place), no H3_SOL_* set: 6 s, 10 s, 6 s, 10 s, then
# H3_SOL_ATTN=0 at 6 s (drive_t880d.py, which checks the forwards' times and the attention log lines itself).
#   run880d.sh <default|short>   (short: 5 s and 4 s, each with the default and with the off switch)
# Python comes from worktrees/t880 (model code as at COMMIT.t880, the head to land); the binaries from #772's built tree,
# whose ttnn and tt_metal equal that commit: no new build. Kernel cache: #772's. Converted weights as run880.sh.
# Output: /home/smarton/fasth3/data/t880/out/<plan>/; job logs in its batch/.
# Ends itself before 600 s (T880_BUDGET 570). Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: pytest passed (the driver's checks held); else failed. A rerun starts over.
set -o pipefail
PLAN=${1:?plan}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t880; C=/home/smarton/fasth3/data/t772; D=$P/t880
W=$P/worktrees/t880; B=$P/worktrees/t772
T0=$(date +%s); END=$((T0 + ${T880_BUDGET:-570}))
want=$(cat $D/COMMIT.t880)
# the model code is pinned, not the head: a later commit on the branch may change tests only
git -C $W diff --quiet $want HEAD -- models ':!models/tt_dit/tests' || { echo "[t880] model code at the head of $W differs from $want"; exit 3; }
git -C $W diff --quiet HEAD -- models || { echo "[t880] models in $W has uncommitted changes"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t880] ttnn or tt_metal in $B differ from $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$C/jit
unset H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE \
  H3_TRANSFORMER_LAYOUT MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS MINIMAX_H3_LOWRES_STEPS \
  MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
LEAF=$E/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
NEED="$H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $LEAF/cache_dict.json"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $P/t863/prompts.json $D/drive_t880d.py"
for f in $NEED; do [ -r $f ] || { echo "[t880] missing $f"; exit 3; }; done
O=$R/out/$PLAN
gens() { [ -f $O/results.jsonl ] && wc -l < $O/results.jsonl || echo 0; }
rm -f $O/done
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T880_ROOT=$O T880_PLAN=$PLAN T880_PROMPTS=$P/t863/prompts.json
export T880_DEADLINE=$((END - 40)) T880_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t880d.py
cp $D/drive_t880d.py $DRV; trap 'rm -f $DRV' EXIT
g0=$(gens); left=$((END - $(date +%s)))
echo "[t880] default smoke plan=$PLAN job=$T880_JOB host=$(hostname) code=$want head=$(git -C $W rev-parse --short HEAD) build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T880|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t880_default 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
g1=$(gens)
echo "[t880] $PLAN rc=$prc passed=$ok gens $g0 -> $g1 done=$([ -e $O/done ] && echo yes || echo no)" | tee -a run.log
if [ $ok = 1 ]; then echo "T880_EXIT=0"; exit 0; fi
echo "T880_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T880_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
