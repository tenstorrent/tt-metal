#!/bin/bash
# run1227.sh <ltx-rt commit> lxd <budget s, at most 570>|check <plan: clip tokens, comma separated> [<optional plan>|-]
# One blx04 broker job of task #1227: one model load, then the plan's reference-mode clips (drive_t1227.py; tokens
# a-s a-d pa-d pa-s fa-d x2a-d): serving's h3-fast-r2v = MiniMax H3 transformer_ref (task ref2va) with the LightX2V ref2v
# 4-step adapter, seed 44, 6 s, 1344x768, kept as lossless yuv420p frames. chain1227.sh submits it:
#   ttp detach --idle-ok "waits on the blx04 broker" lxd -- bash chain1227.sh lxd lxd a-s,pa-d,x2a-d,fa-d,a-d pa-s 2
# Set: MINIMAX_H3_LOWRES_STEPS=0 as serving sets for adapter modes (ltx_server/h3.py OFF_ENV), and H3_SOL_ATTN=1 (serving
# sets 0; job 411 ran with 0) so one process can render both attention patterns: a dense clip sets H3_SOL_DENSE_JOB=1
# for its own request. As task 1205's jobs: MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1.
# Serving's worker also sets TT_DIT_CACHE_VERIFY=1 and TT_METAL_OPERATION_TIMEOUT_SECONDS=180: left unset here.
# The adapter, its strength and the shifts are arguments of the driver's create_pipeline, not environment.
# The transformer's converted weights: the leaf job 411 used (links into serving's cache, copied by prep1227.sh as
# links): nothing of ours can write into serving's cache (the driver also refuses to convert or write on a miss).
# exit: 0 every plan clip is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1227; D=$P/t1227
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
[ "$LABEL" = lxd ] || { echo "T1227_INPUT this runner renders label lxd (got $LABEL)"; exit 2; }
for t in ${PLAN//,/ } ${OPT//,/ }; do
  case $t in a-s | a-d | pa-d | pa-s | fa-d | x2a-d | p-d | p-s | da-d | bx2a-d | sa-d | sl-d | ha-d | f22a-d | f124a-d | sp-d | fp-d) ;; *) echo "T1227_INPUT no clip token $t"; exit 2 ;; esac
done
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1227_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1227_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1227_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1227_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1227_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
unset H3_VAE_TILE_OVERLAP H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_SOL_POOLED \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS H3_TASK H3_SERVES_T2V MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE \
  TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH \
  MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY \
  MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
  MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED \
  H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS \
  MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB H3_SOL_DENSE_STEPS_JOB MINIMAX_H3_REFINE_STEPS MINIMAX_H3_REFINE_DENOISE \
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE MINIMAX_H3_FIRST_LATENT_HOLD \
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16 \
  MINIMAX_H3_DRAM_PROBE
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
# Sol on for the process, so a clip can run ddss; a dense clip sets H3_SOL_DENSE_JOB=1 for its own request (the driver)
export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=1 T1227_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN
export T1227_ADAPTER=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
E=$TT_DIT_CACHE_DIR/minimax-h3
LX=transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0
SRC=/home/sulphur/tt_dit_cache/minimax-h3/minimax-h3/$LX/TP4_0_SP8_1_mesh4x8_bf16  # serving's leaf: read only
DST=$E/$LX/TP4_0_SP8_1_mesh4x8_bf16
if [ ! -e $DST/cache_dict.json ]; then  # our leaf: links to serving's tensor files, our own marker (also made by `check`)
  n=$(ls $SRC/*.tensorbin 2>/dev/null | wc -l)
  [ "$n" = 534 ] && [ -e $SRC/cache_dict.json ] || { echo "T1227_INPUT serving's leaf $SRC: $n tensor files (534 wanted) or no marker"; exit 3; }
  rm -rf "$DST.new"
  mkdir -p "$DST.new" && ln -s $SRC/*.tensorbin "$DST.new/" && : > "$DST.new/cache_dict.json" && mv -T "$DST.new" "$DST" \
    || { echo "T1227_INPUT could not make the leaf $DST"; exit 3; }
  echo "T1227 leaf made: $DST, $n links into $SRC, nothing copied"
fi
[ "$(ls $DST/*.tensorbin 2>/dev/null | wc -l)" = 534 ] || { echo "T1227_INPUT the leaf $DST does not hold 534 tensor files"; exit 3; }
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32 (blx04 job 153 wrote it)
O=$R/out/$LABEL
export T1227_ROOT=$O T1227_LABEL=$LABEL T1227_CASES=$R/cases.json T1227_PLAN=$PLAN T1227_OPT=$OPT
for f in $T1227_ADAPTER $DST/cache_dict.json $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer_ref \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC \
  $T1227_CASES $R/frames/ex4-first.png $R/frames/ex4-last.png $R/frames/ex4-sheet.jpg $R/frames/ex2-first.png $R/frames/ex2-last.png \
  $R/frames/ex4dim-first.png $R/frames/ex4dim-last.png $R/frames/ex2bright-first.png $R/frames/ex2bright-last.png \
  $R/frames/ex4s-first.png $R/frames/ex4s-last.png $R/frames/ex4h-first.png $R/frames/ex4h-last.png \
  $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1227_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1227_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1227 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, adapter ${T1227_ADAPTER:-none}, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1227.py
if [ "${T1227_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1227_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1227_ROOT=$R/tmp/collect T1227_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1227) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1227' $DRIVER 2>/dev/null || { echo "T1227_INPUT the driver $DRIVER is not ready"; exit 3; }
# a clip's lossless size in bytes: the sized clips (drive_t1227.py SIZES), else job 411's 158 frames at 1344x768
bytes() { case $1 in sa-d) echo $((124 * 384 * 448)) ;; sl-d) echo $((158 * 384 * 448)) ;; ha-d) echo $((124 * 768 * 896)) ;; f22a-d) echo $((22 * 1152 * 1344)) ;; *) echo $((158 * 1152 * 1344)) ;; esac; }
todo=
for t in ${PLAN//,/ }; do
  [ -s $O/$LABEL-$t-s44.json ] && [ "$(stat -c %s $O/$LABEL-$t-s44.yuv 2>/dev/null)" = $(bytes $t) ] || todo="$todo $t"
done
[ -n "$todo" ] || { echo "T1227 $LABEL: every clip of $PLAN is kept already, nothing rendered"; exit 0; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1227_COMMIT=$want
export HOME=$O/home T1227_DEADLINE=$((START + BUDGET - 40)) T1227_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1227_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" adapter "$T1227_ADAPTER" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1227_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1227 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1227 $LABEL: ok"; exit 0; fi
  echo "T1227 $LABEL: the test passed but not every plan clip is kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1227 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1227 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1227_PYTEST_FAIL $LABEL rc=$prc"; exit 6
