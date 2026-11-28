#!/bin/bash
# t958 blx04 broker job (from t908's run908.sh and t946's run946.sh): the e2e of #908's landing head. One model
# load, HyperFlow as sulphur serves it (base H3 + the HyperFlow 8-step LoRA, shifts 12 and 3) with no Sol and no
# low-res variable set, so every clip takes the head's defaults: 6 s and 10 s, text and image jobs, then one block
# with H3_SOL_ATTN=0 (drive_t958.py). A rerun resumes after the timed clips kept.
# Python comes from the snapshot prep958.sh made (the landing head); the binaries and kernel cache are #946's
# (its ttnn and tt_metal equal that commit). Converted weights: links to #828's.
# Output: /home/smarton/fasth3/data/t958/out/e2e/. Ends itself before 600 s (T958_BUDGET 570). Disk is checked by
# device-lint before the submit, not here (#804).
# Exit 0: pytest passed (blocks may be left: the chain reads the done marker and submits it again); else failed.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t958; D=$P/t958
W=$R/tree; B=$P/worktrees/t946
T0=$(date +%s); END=$((T0 + ${T958_BUDGET:-570}))
want=$(cat $W/COMMIT 2>/dev/null) || { echo "[t958] no snapshot in $W: run prep958.sh"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t958] ttnn or tt_metal in $B differ from $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B TT_METAL_RUNTIME_ROOT=$B TT_METAL_CACHE=/home/smarton/fasth3/data/t946/jit
export PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
unset CI TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_DIR TT_METAL_WATCHER H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT \
  MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID H3_VAE_ASSEMBLE_BESIDE_DECODE \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES \
  MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3
export T958_LORA=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
NEED="$T958_LORA $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/vision_tower $R/keys/key_first.png $R/keys/key_last.png"
NEED="$NEED $D/drive_t958.py"
for f in $NEED; do [ -r $f ] || { echo "[t958] missing $f"; exit 3; }; done
O=$R/out/${T958_KEY:-e2e}
gens() { [ -f $O/results.jsonl ] && wc -l < $O/results.jsonl || echo 0; }
[ ! -e $O/done ] || { echo "[t958] done already"; echo "T958_EXIT=0"; exit 0; }
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T958_ROOT=$O T958_KEYS=$R/keys
export T958_DEADLINE=$((END - 40)) T958_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t958.py
cp $D/drive_t958.py $DRV; trap 'rm -f $DRV' EXIT
g0=$(gens); left=$((END - $(date +%s)))
echo "[t958] job=$T958_JOB host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T958|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t958 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
g1=$(gens)
echo "[t958] rc=$prc passed=$ok gens $g0 -> $g1 done=$([ -e $O/done ] && echo yes || echo no)" | tee -a run.log
if [ $ok = 1 ]; then echo "T958_EXIT=0"; exit 0; fi
echo "T958_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T958_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
