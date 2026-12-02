#!/bin/bash
# t1110 device job. Usage: run1110.sh <commit> <label> [<budget s>|check]
#   Runs drive_t1110.py, one model load: Mystic 0.25 (label turbo: the plain Turbo file, output in dev-turbo/), case
#   ex4, start frame only, seed 42, 8 forwards all dense
#   (H3_SOL_ATTN=0), one request per cell of its list (T1110_CELLS narrows it), each checked against the deadline first.
# Tree: the copy of <commit> under the task's data folder, on task 889's build. Ends itself before its limit: 600 s,
# never more (user msg #945). Environment as run1106.sh's (task 1106) without the learned upscaler; the bucket ladder
# is the tree's own.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1110; D=$P/t1110
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1110_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1110_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1110_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1110_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }

source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC

case $LABEL in
ctl|ctl2|turbo)
  unset H3_VAE_TILE_OVERLAP H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
    H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
    MINIMAX_H3_DIT_FSDP MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
    H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE \
    TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH \
    MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY \
    MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
    MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED \
    H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS \
    MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB H3_SOL_DENSE_STEPS_JOB MINIMAX_H3_REFINE_STEPS MINIMAX_H3_REFINE_DENOISE \
    MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER T1110_CELLS T1110_WEIGHTS
  export H3_SOL_ATTN=0 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160  # every forward dense; AdaLN rows as task 1106's job
  export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
    MINIMAX_H3_PROMPT_REUSE=0 TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
  M=v1tm025; O=$R/dev
  [ $LABEL != turbo ] || { M=v1t; O=$R/dev-turbo; export T1110_WEIGHTS=turbo; }
  export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$M.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
  E=$R/dit_cache/minimax-h3
  [ ! -s $D/cells.$LABEL ] || export T1110_CELLS=$(tr -d ' \n' < $D/cells.$LABEL)
  export T1110_ROOT=$O T1110_IN=$R/in
  DRIVER=$D/drive_t1110.py; KEY=test_t1110_job
  LEAF=$E/comfy_pruned_${M}_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln
  for f in $DRIVER $H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
    $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
    $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
    $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
    $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $TT_METAL_CACHE $T1110_IN/first.jpg $T1110_IN/prompt-video.txt; do
    [ -e "$f" ] || { echo "T1110_INPUT missing $f"; exit 3; }
  done
  [ -z "$(find $R/dit_cache -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1110_INPUT broken link under $R/dit_cache"; exit 3; } ;;
*) echo "T1110_INPUT unknown label $LABEL"; exit 2 ;;
esac
# The Turbo control does not wait behind the sweep: it decides a run of hours (coordinator update of 17:05 PST 12-01).
if [ "$BUDGET" = check ] && [ $LABEL != turbo ] && ls $D/chain1110-*.ran > /dev/null 2>&1; then
  # A submit after our first job (a retry, a second chain) goes behind the strength sweep (coordinator update of
  # 16:07 PST 12-01): only once a job of task #1109 with a higher id than our last job is in the broker's queue or
  # its recent list, or 30 minutes after our last job ended (a note then says so). The chain waits here.
  last=$(cat $D/chain1110-*.ran | sort -n | tail -1); ended=$(stat -c %Y $(ls -t $D/chain1110-*.ran | head -1))
  sweep() { tt-device-mcp status 2>/dev/null | grep '/t1109/' | awk -v last="$last" '{ for (i = 1; i <= NF; i++) if ($i ~ /^[0-9][0-9][0-9]$/) { if ($i + 0 > last + 0) found = 1; break } } END { exit !found }'; }
  until sweep; do
    if [ $(( $(date +%s) - ended )) -ge 1800 ]; then
      ttp note "task #1110: no job of task #1109 reached the blx04 broker in the 30 minutes after our job $last ended: our next job is submitted now (coordinator update of 16:07 PST)" > /dev/null 2>&1 || true
      break
    fi
    sleep 60
  done
fi
[ "$BUDGET" != check ] || { echo "T1110 check ok: $LABEL on $SHA, build $BUILD, cells ${T1110_CELLS:-all}"; exit 0; }

left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
export HOME=$O/home T1110_DEADLINE=$((START + BUDGET - 40)) T1110_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1110_JOB" cache "$TT_METAL_CACHE" cells "${T1110_CELLS:-all}"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1110_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k $KEY 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  echo "T1110 $LABEL: ok"; exit 0
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1110 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1110_PYTEST_FAIL $LABEL rc=$prc"; exit 6
