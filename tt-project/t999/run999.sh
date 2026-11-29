#!/usr/bin/env bash
# t999 device job on blx04 (from t974's run974.sh): one model load of LightX2V (the 4-step fl2v adapter) as sulphur
# serves h3-fast, every switch unset, test_t999_drive.py on one commit: the 10 s first-and-last-frame, 10 s start-frame
# and 6 s first-and-last-frame clips with the vision tower's kept position embeddings dropped before each request
# (base) and kept (head), 3 timed clips each, and the identity check of the two arms.
#   run999.sh <commit>
# Python comes from the tree snapshot prep999.sh made of <commit> (/home/smarton/fasth3/data/t999/tree-<sha12>); the
# binaries from tt-project/worktrees/t941, whose ttnn and tt_metal equal that commit: no new build.
# Kernel cache: /home/smarton/fasth3/data/t999/jit (prep999.sh). Converted weights: #772's, read in place.
# Exit 0: every cell is done and every check held. 7: out of time, a rerun resumes after the clips recorded.
# 3: a set-up fault (prep999.sh not run, a file missing). Else pytest's failure. Ends itself before 600 s. Disk is
# checked by device-lint before the submit, not here (#804).
set -o pipefail
SHA=${1:?commit}
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=$P/t999; R=/home/smarton/fasth3/data/t999; C=/home/smarton/fasth3/data/t772
W=$R/tree-${SHA:0:12}; B=$P/worktrees/t941
T0=$(date +%s); END=$((T0 + 570))
CELLS=f243_fl2v,f243_i2v,f158_fl2v
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t999_drive.py
CODE=$(cat $W/COMMIT 2>/dev/null)
[ -n "$CODE" ] && [ "${CODE:0:${#SHA}}" = "$SHA" ] || { echo "[t999] no tree snapshot of $SHA: run prep999.sh"; echo "T999_EXIT=3"; exit 3; }
cmp -s $D/test_t999_drive.py $DRV || { echo "[t999] the driver in the snapshot is stale: run prep999.sh"; echo "T999_EXIT=3"; exit 3; }
git -C $B diff --quiet $CODE -- ttnn tt_metal || { echo "[t999] ttnn or tt_metal in $B differ from $CODE"; echo "T999_EXIT=3"; exit 3; }
source $G/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset CI TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_DIR TT_METAL_WATCHER H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT \
  MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID H3_VAE_ASSEMBLE_BESIDE_DECODE \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES \
  MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE \
  MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY H3_TASK H3_STEPS
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$C/dit_cache/all MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$TT_DIT_CACHE_DIR/minimax-h3
LORA=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
NEED="$LORA $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $C/key_first.png $C/key_last.png"
NEED="$NEED $E/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 $E/text_encoder $E/vision_tower"
NEED="$NEED $E/vae_decoder_t7_h16_w16_pxdenorm $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 $TT_METAL_CACHE"
for f in $NEED; do [ -r $f ] || { echo "[t999] missing $f"; echo "T999_EXIT=3"; exit 3; }; done
OUT=$R/out; mkdir -p $OUT/home $R/tmp; cd $OUT
export HOME=$OUT/home T999_ROOT=$OUT T999_CELLS=$CELLS T999_KEYS=$C T999_LORA=$LORA T999_SEEDS=0,1,2
export T999_DEADLINE=$((END - 40)) T999_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
rows() { cat $OUT/f*/results.jsonl 2>/dev/null | wc -l; }
had=$(rows)
echo "[t999] cells=$CELLS job=$T999_JOB host=$(hostname) code=$CODE build=$B $(TZ=America/Los_Angeles date '+%F %T') PST" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T999|PYTHONPATH)' | sort >> run.log
left=$((END - $(date +%s)))
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t999 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
ok=0; grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
all=1; for c in ${CELLS//,/ }; do [ -e $c/done ] || all=0; done
echo "[t999] pytest rc=$prc ok=$ok all=$all clips $had -> $(rows) in $(( $(date +%s) - T0 )) s" | tee -a run.log
if [ $ok = 1 ] && [ $all = 1 ]; then echo "$CODE job $T999_JOB" > all.done; echo "T999_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || { [ $prc = 124 ] && [ $(( $(date +%s) - T0 )) -ge 150 ]; }; then
  echo "[t999] out of time, a rerun resumes"; echo "T999_EXIT=7"; exit 7
fi
echo "T999_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
RC=${prc/#0/6}; echo "T999_EXIT=$RC"; exit $RC
