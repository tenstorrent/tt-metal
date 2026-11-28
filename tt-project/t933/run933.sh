#!/bin/bash
# t933 blx04 broker job (from run929d.sh): one model load, 10Eros-Max Mystic as sulphur serves it
# (/home/sulphur/models/v1/v1tm.safetensors, read in place), one plan of drive_t933.py.
#   run933.sh <preset|t2va|ref2va|default10> <commit>
# Python comes from the tree snapshot prep933.sh made of <commit> (/home/smarton/fasth3/data/t933/tree-<sha12>); the
# binaries from #772's built tree, whose ttnn and tt_metal equal that commit: no new build. Kernel cache: #772's.
# Converted weights: /home/smarton/fasth3/data/t933/dit_cache (links; prep933.sh).
# Output: /home/smarton/fasth3/data/t933/out/<plan>/; job logs in its batch/.
# Ends itself before 600 s (T933_BUDGET 570). Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: pytest passed (every gen the plan had time for ran); else failed. A rerun starts over.
set -o pipefail
PLAN=${1:?plan}; SHA=${2:?commit}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t933; C=/home/smarton/fasth3/data/t772; D=$P/t933
W=$R/tree-${SHA:0:12}; B=$P/worktrees/t772
T0=$(date +%s); END=$((T0 + ${T933_BUDGET:-570}))
want=$(cat $W/COMMIT 2>/dev/null)
[ -n "$want" ] && [ "${want:0:${#SHA}}" = "$SHA" ] || { echo "[t933] no tree snapshot of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t933] ttnn or tt_metal in $B differ from $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$C/jit
unset H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE \
  H3_TRANSFORMER_LAYOUT MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS MINIMAX_H3_LOWRES_STEPS \
  MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
K=$R/dit_cache
export TT_DIT_CACHE_DIR=$K MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$K/minimax-h3
FILE=v1tm; [ "$PLAN" != preset ] || FILE=v1t  # the preset's landing e2e runs 10Eros-Max Turbo, as the coordinator ordered
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$FILE.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
LEAF=$E/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
NEED="$H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $LEAF/cache_dict.json"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $P/t863/prompts.json $D/drive_t933.py $D/fasth3_ab.py $R/keys/key_first.png"
for f in $NEED; do [ -r $f ] || { echo "[t933] missing $f"; exit 3; }; done
O=$R/out/$PLAN
gens() { [ -f $O/results.jsonl ] && wc -l < $O/results.jsonl || echo 0; }
rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T933_ROOT=$O T933_PLAN=$PLAN T933_PROMPTS=$P/t863/prompts.json T933_KEYS=$R/keys T933_DIR=$D
export T933_DEADLINE=$((END - 40)) T933_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t933.py
cp $D/drive_t933.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t933] plan=$PLAN job=$T933_JOB host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T933|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t933 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
echo "[t933] $PLAN rc=$prc passed=$ok gens=$(gens) done=$([ -e $O/done ] && echo yes || echo no) stopped=$([ -e $O/stopped ] && cat $O/stopped || echo no)" | tee -a run.log
if [ $ok = 1 ]; then echo "T933_EXIT=0"; exit 0; fi
echo "T933_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T933_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
