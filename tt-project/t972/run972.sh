#!/usr/bin/env bash
# t972 device job on blx04 (from run946.sh): one model load of FastH3 with the ref2v 4-step adapter as sulphur
# serves h3-fast-r2v, one clip length, the cells <f>_ref and <f>_t2v, each dense then Sol (test_t972_drive.py).
#   run972.sh <frames: 158|243>
# Exit 0: both cells of the length are done. 7: out of time, a rerun resumes after the clips kept. 3: a set-up
# fault (prep972.sh not run, a file missing). Else pytest's failure. Ends itself before 600 s. Disk is checked by
# device-lint before the submit, not here (#804).
set -o pipefail
F=${1:?frames}
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=$P/t972; R=/home/smarton/fasth3/data/t972; W=$R/tree; B=$P/worktrees/t941
CODE=f978620f6b359e68ca6f3559b8257ab3c987a595
T0=$(date +%s); END=$((T0 + 570))
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t972_drive.py
[ "$(cat $W/COMMIT 2>/dev/null)" = $CODE ] || { echo "[t972] no tree snapshot of $CODE: run prep972.sh"; echo "T972_EXIT=3"; exit 3; }
cmp -s $D/test_t972_drive.py $DRV || { echo "[t972] the driver in the snapshot is stale: run prep972.sh"; echo "T972_EXIT=3"; exit 3; }
source $G/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=/home/smarton/fasth3/data/t772/jit  # the project's shared kernel cache (t941's jobs on this build wrote it; t960's ref2va kernels merged in)
unset CI TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_DIR TT_METAL_WATCHER H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT \
  MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID H3_VAE_ASSEMBLE_BESIDE_DECODE \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES \
  MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE \
  MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY H3_TASK H3_STEPS
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$TT_DIT_CACHE_DIR/minimax-h3
LORA=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
KEYS=/home/smarton/fasth3/data/t772
NEED="$LORA $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer_ref $KEYS/key_first.png"
NEED="$NEED $E/text_encoder $E/vision_tower $E/vae_decoder_t7_h16_w16_pxdenorm $TT_METAL_CACHE"
NEED="$NEED $E/transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0/TP4_0_SP8_1_mesh4x8_bf16"
for f in $NEED; do [ -r $f ] || { echo "[t972] missing $f"; echo "T972_EXIT=3"; exit 3; }; done
OUT=$R/out; mkdir -p $OUT/home $R/tmp; cd $OUT
PLAN="f${F}_ref=dense,sol;f${F}_t2v=dense,sol"
export HOME=$OUT/home T972_ROOT=$OUT T972_PLAN=$PLAN T972_FRAMES=$F T972_KEYS=$KEYS T972_LORA=$LORA T972_SEEDS=0,1
export T972_DEADLINE=$((END - 40)) T972_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*} T972_KERNELS=$TT_METAL_CACHE
had=$(cat $OUT/f${F}_*/results.jsonl 2>/dev/null | wc -l)
echo "[t972] plan=$PLAN job=$T972_JOB host=$(hostname) code=$CODE build=$B $(TZ=America/Los_Angeles date '+%F %T') PST" | tee -a run.log
left=$((END - $(date +%s)))
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t972 2>&1 | tee run.$F.last.log; prc=${PIPESTATUS[0]}
now=$(cat $OUT/f${F}_*/results.jsonl 2>/dev/null | wc -l)
ok=0; grep -qE "^=+ 1 passed" run.$F.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.$F.last.log && ok=1
echo "[t972] frames=$F pytest rc=$prc ok=$ok clips $had -> $now in $(( $(date +%s) - T0 )) s" | tee -a run.log
if [ $ok = 1 ] && [ -e f${F}_ref/done ] && [ -e f${F}_t2v/done ]; then echo "T972_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || { [ $prc = 124 ] && [ $(( $(date +%s) - T0 )) -ge 150 ]; }; then
  echo "[t972] out of time, a rerun resumes"; echo "T972_EXIT=7"; exit 7
fi
echo "T972_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.$F.last.log | cut -c1-200)" | tee -a run.log
RC=${prc/#0/6}; echo "T972_EXIT=$RC"; exit $RC
