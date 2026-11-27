#!/bin/bash
# t863 blx04 broker job (from t828's run828.sh): one model load, 10Eros-Max v1.0 Turbo as sulphur serves it
# (/home/sulphur/models/v1/v1t.safetensors, read in place), 6 s text jobs, every plan entry that fits
# (test_t863_drive.py: the Sol arm switches per request). A rerun resumes after the timed gens kept.
#   run863.sh <arm>:<prompt>+<prompt>[,<arm>:...] [seeds=0,1]
# Python comes from worktrees/t863 (at COMMIT.t863, the tree #828 ran); the binaries from #772's built tree, whose
# ttnn and tt_metal equal that commit: no new build. Kernel cache: #772's. Converted weights:
# /home/smarton/fasth3/data/t863/dit_cache (links to the entries #828 used; no conversion).
# Output: /home/smarton/fasth3/data/t863/out/v1/<arm>/; job logs in out/v1/batch/.
# Ends itself before 600 s (T863_BUDGET 570). Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: pytest passed (entries may be left: the chain reads the done markers and submits it again); else failed.
set -o pipefail
PLAN=${1:?plan}; SEEDS=${2:-0,1}
# entries added after the chain started (plan.extra, same form): run after the chain's own, in the same job
X=/home/smarton/fasth3/tt-metal/tt-project/t863/plan.extra; [ -s $X ] && PLAN="$PLAN,$(tr -d ' \n' < $X)"
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t863; C=/home/smarton/fasth3/data/t772; D=$P/t863
W=$P/worktrees/t863; B=$P/worktrees/t772
T0=$(date +%s); END=$((T0 + ${T863_BUDGET:-570}))
want=$(cat $D/COMMIT.t863)
[ "$(git -C $W rev-parse HEAD)" = "$want" ] || { echo "[t863] $W is not at $want"; exit 3; }
git -C $W diff --quiet $want -- models || { echo "[t863] models in $W differ from $want"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t863] ttnn or tt_metal in $B differ from $want"; exit 3; }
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
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
LEAF=$E/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
NEED="$H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $LEAF/cache_dict.json"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $D/prompts.json"
for f in $NEED; do [ -r $f ] || { echo "[t863] missing $f"; exit 3; }; done
entries_left() {
  local e n=0
  for e in ${PLAN//,/ }; do [ -e $R/out/v1/${e%%:*}/done.${e#*:}.${SEEDS//,/+} ] || n=$((n + 1)); done
  echo $n
}
gens() { local n=0 f; for f in $R/out/v1/*/results.jsonl; do [ -f "$f" ] && n=$((n + $(wc -l < "$f"))); done; echo $n; }
[ "$(entries_left)" != 0 ] || { echo "[t863] every plan entry is done already"; echo "T863_EXIT=0"; exit 0; }
OUT=$R/out/v1/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T863_PLAN=$PLAN T863_ROOT=$R/out/v1 T863_SEEDS=$SEEDS T863_PROMPTS=$D/prompts.json
export T863_DEADLINE=$((END - 40)) T863_BOX="blx04" T863_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t863_drive.py
cp $D/test_t863_drive.py $DRV; trap 'rm -f $DRV' EXIT
g0=$(gens); left=$((END - $(date +%s)))
echo "[t863] plan=$PLAN seeds=$SEEDS job=$T863_JOB host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T863|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t863 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
todo=$(entries_left); g1=$(gens)
echo "[t863] $PLAN rc=$prc passed=$ok gens $g0 -> $g1 entries left: $todo" | tee -a run.log
# a passed pytest with entries left is a clean end (out of time): the chain reads the done markers and submits again
if [ $ok = 1 ]; then echo "T863_EXIT=0"; exit 0; fi
echo "T863_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T863_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
