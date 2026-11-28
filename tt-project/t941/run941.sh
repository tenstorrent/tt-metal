#!/bin/bash
# t941 blx04 broker job (from run933.sh and run821.sh): one model load, LightX2V (the 4-step adapter) with sulphur's
# settings, one plan of drive_t941.py on one commit.
#   run941.sh <a|b> <commit>
# Python comes from the tree snapshot prep941.sh made of <commit> (/home/smarton/fasth3/data/t941/tree-<sha12>); the
# binaries from #772's built tree, whose ttnn and tt_metal equal that commit: no new build. Kernel cache and converted
# weights: #772's. Output: /home/smarton/fasth3/data/t941/out/<plan>/; job logs in its batch/.
# Ends itself before 600 s (T941_BUDGET 570). Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: pytest passed (every check of the plan held); else failed. A rerun starts over.
set -o pipefail
PLAN=${1:?plan}; SHA=${2:?commit}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t941; C=/home/smarton/fasth3/data/t772; D=$P/t941
W=$R/tree-${SHA:0:12}; B=${3:-$P/worktrees/t772}
T0=$(date +%s); END=$((T0 + ${T941_BUDGET:-570}))
want=$(cat $W/COMMIT 2>/dev/null)
[ -n "$want" ] && [ "${want:0:${#SHA}}" = "$SHA" ] || { echo "[t941] no tree snapshot of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t941] ttnn or tt_metal in $B differ from $want"; exit 3; }
[ $B = $P/worktrees/t772 ] || git -C $B diff --quiet "$(cat $D/COMMIT.t941)" -- ttnn tt_metal || { echo "[t941] $B is not built at its sources"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$C/jit
unset H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE \
  H3_TRANSFORMER_LAYOUT MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS MINIMAX_H3_LOWRES_STEPS \
  MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$C/dit_cache/all MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$TT_DIT_CACHE_DIR/minimax-h3
LORA=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
NEED="$LORA $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $D/drive_t941.py $C/key_first.png $C/key_last.png"
for f in $NEED; do [ -r $f ] || { echo "[t941] missing $f"; exit 3; }; done
O=$R/out/$PLAN
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
[ ! -f $O/results.jsonl ] || mv $O/results.jsonl $O/results.$T0.jsonl  # a rerun after a preempt starts its own record
rm -f $O/done
export HOME=$OUT/home T941_ROOT=$O T941_PLAN=$PLAN T941_KEYS=$C T941_LORA=$LORA
export T941_DEADLINE=$((END - 40)) T941_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t941.py
cp $D/drive_t941.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t941] plan=$PLAN job=$T941_JOB host=$(hostname) code=$want build=$B $(TZ=America/Los_Angeles date '+%F %T') PST" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T941|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t941 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
echo "[t941] $PLAN rc=$prc passed=$ok rows=$(wc -l < $O/results.jsonl 2>/dev/null || echo 0) done=$([ -e $O/done ] && echo yes || echo no)" | tee -a run.log
if [ $ok = 1 ]; then echo "T941_EXIT=0"; exit 0; fi
echo "T941_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T941_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
