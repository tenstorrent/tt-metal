#!/bin/bash
# t809 device job (blx04 broker): run809.sh <smoke|f243|f158|f243x>.
# smoke: the flag set from the start (the product builds row-parallel and writes its weight cache), one clip pair
# a length. f243, f158: flag off and on as blocks in one process; f158 also runs seeds 2-4 when under 40 dB;
# f243x does that for 243 frames. Exit 0: the set is done; 7: out of time, progress kept, a rerun resumes.
set -o pipefail
SET=${1:?set}
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t809; R=/home/smarton/fasth3/data/t809
W=$R/tree; B=$G/tt-project/worktrees/t764
HEAD_SHA=e3cdf8f2589caae6483336efd29787887c24ed5a
case $SET in
  smoke) MODE=smoke; FRAMES=; EXTRAS=0; MARK=$R/out/smoke/done ;;
  f243) MODE=ab; FRAMES=243; EXTRAS=0; MARK=$R/out/f243/done ;;
  f158) MODE=ab; FRAMES=158; EXTRAS=1; MARK=$R/out/f158/done-extras ;;
  f243x) MODE=ab; FRAMES=243; EXTRAS=1; MARK=$R/out/f243/done-extras ;;
  *) echo "[t809] unknown set $SET"; exit 2 ;;
esac
T0=$(date +%s); END=$((T0 + 570))
[ "$(cat $W/COMMIT 2>/dev/null)" = $HEAD_SHA ] || { echo "[t809] $W is not a snapshot of $HEAD_SHA"; exit 3; }
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t809_drive.py
cmp -s $D/test_t809_drive.py $DRV || { echo "[t809] driver in the snapshot is stale: run prep809.sh"; exit 3; }
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "[t809] built tree $B differs from $HEAD_SHA"; exit 3; }
source $G/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT \
  MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID H3_VAE_ASSEMBLE_BESIDE_DECODE \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES \
  MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  MINIMAX_H3_TO_OUT_ROW_PARALLEL
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
E=$R/dit_cache/minimax-h3
LEAF=$E/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln
NEED="$B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $E/text_encoder"
NEED="$NEED $E/vae_decoder_t7_h16_w16_pxdenorm $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3"
NEED="$NEED $H3_TRANSFORMER_FILE $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json"
if [ $MODE = smoke ]; then
  export MINIMAX_H3_TO_OUT_ROW_PARALLEL=1
else
  NEED="$NEED ${LEAF}_to_out_rp/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $R/out/smoke/done"
fi
for f in $NEED; do [ -r $f ] || { echo "[t809] missing $f"; exit 3; }; done
[ ! -e $MARK ] || { echo "[t809] set $SET already done"; echo "T809_EXIT=0"; exit 0; }
OUT=$R/out/batch-$SET; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T809_ROOT=$R/out T809_MODE=$MODE T809_FRAMES=$FRAMES T809_EXTRAS=$EXTRAS T809_LENGTHS=243,158
export T809_DEADLINE=$((END - 40)) T809_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
left=$((END - $(date +%s)))
echo "[t809] set=$SET mode=$MODE frames=${FRAMES:-243,158} extras=$EXTRAS job=$T809_JOB $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T809|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t809 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
RC=${prc/#0/6}
if [ $ok = 1 ] && [ -e $MARK ]; then RC=0
elif [ $ok = 1 ]; then RC=7; echo "[t809] out of time, progress kept" | tee -a run.log
elif [ $(($(date +%s) - T0)) -ge 150 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' run.last.log; }; then
  RC=7; echo "[t809] timed out after a long run, caches kept" | tee -a run.log
else
  echo "T809_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
fi
echo "T809_EXIT=$RC"; exit $RC
