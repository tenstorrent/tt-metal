#!/bin/bash
# run1288.sh <ltx-rt commit> lxa|twin <budget s, at most 570>|check <plan: clip tokens, comma separated>
# One blx04 broker job of task #1288 on the ltx-rt tree copy: one model load, then the plan's clips (drive_t1288.py), kept
# as lossless yuv420p frames. A scripted copy of t1275/run1275.sh (make1288.py). chain1288.sh submits it.
#  lxa  (job A): job 477's load line unchanged (MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1,
#       MINIMAX_H3_LOWRES_STEPS=0, H3_SOL_ATTN=1 with every forward dense per request). Plan ap-d,mp-d:
#       ap-d = ex4's two pictures plain at 1344x768 x 124 (the authors' workflow shape); mp-d = the same pictures
#       at 1152x640 x 158 (resized by the pipeline's own 'match' rule); shifts 12 / 3 on both.
#  twin (job B): ltx-rt set like tt-metal main. Environment = blx04 job 514's (MINIMAX_H3_MODEL_PATH and TT_DIT_CACHE_DIR
#       only: no LTX_TRACED, no MINIMAX_H3_WARMUP_SKIP_DECODE_WARM, no MINIMAX_H3_DYNAMIC_LENGTH) plus the 'set like main'
#       switches of t1257/NOTES.md; the pipeline is built with job 514's kwargs (T1288_MAIN=1). Plan fp-d = job 514's request, with the stage saves.
# The transformer's converted weights: this task's own leaf (links); the driver refuses to convert or write on a miss.
# exit: 0 every plan clip is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1275; Q=/home/smarton/fasth3/data/t1288; D=$P/t1288  # R: 1275's inputs, read in place; Q: this task's outputs
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
case $LABEL in lxa | twin) ;; *) echo "T1288_INPUT this runner renders labels lxa and twin (got $LABEL)"; exit 2 ;; esac
for t in ${PLAN//,/ }; do
  case $LABEL:$t in lxa:ap-d | lxa:mp-d | twin:fp-d) ;; *) echo "T1288_INPUT no clip token $t for $LABEL"; exit 2 ;; esac
done
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1288_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1288_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1288_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1288_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1288_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_|T1288_)[A-Za-z0-9_]*'); do [ "$v" = T1288_COLLECT ] || unset "$v"; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$R/dit_cache
if [ $LABEL = lxa ]; then  # job 477's load line (run1227.sh), unchanged
  export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
  export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=1 T1288_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN
else  # job 514's environment plus the 'set like main' switches (t1257/NOTES.md lines 24-26)
  export MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 \
    H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 H3_VAE_ENCODER_BF16=1 T1288_MAIN=1
  export T1288_SET=MINIMAX_H3_AGMM_MODE,MINIMAX_H3_QKV_MM_FIDELITY,MINIMAX_H3_FF_UP_MM_FIDELITY,MINIMAX_H3_SDPA_MM_FIDELITY,H3_SOL_ATTN,MINIMAX_H3_LOWRES_STEPS,MINIMAX_H3_STEP_CACHE,MINIMAX_H3_ADALN_PRECOMPUTE,H3_VAE_ENCODER_BF16
fi
export T1288_ADAPTER=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
E=$TT_DIT_CACHE_DIR/minimax-h3
LX=transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0
DST=$E/$LX/TP4_0_SP8_1_mesh4x8_bf16  # this task's own leaf (links to the tensor files jobs 477 and 514 read)
[ "$(ls $DST/*.tensorbin 2>/dev/null | wc -l)" = 534 ] || { echo "T1288_INPUT the leaf $DST does not hold 534 tensor files"; exit 3; }
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, job 477's
[ $LABEL = lxa ] || ENC=$E  # the twin's bf16 encoder leaf is not on disk: this small leaf is converted into this task's own cache
O=$Q/out/$LABEL
export T1288_ROOT=$O T1288_LABEL=$LABEL T1288_CASES=$R/cases.json T1288_PLAN=$PLAN T1288_OPT=$OPT
for f in $T1288_ADAPTER $DST/cache_dict.json $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer_ref \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $T1288_CASES $R/frames/ex4-first.png $R/frames/ex4-last.png $R/frames/ex4h-first.png $R/frames/ex4h-last.png \
  $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1288_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1288_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
SW="$(env | grep -E '^(H3_|MINIMAX_H3_|LTX_|TT_DIT_)' | sort | tr '\n' ' ')"
[ "$BUDGET" != check ] || { echo "T1288 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, adapter $T1288_ADAPTER, load switches $SW"; exit 0; }
DRIVER=$D/drive_t1288.py
if [ "${T1288_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1288_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $Q/tmp && T1288_ROOT=$Q/tmp/collect T1288_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1288) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1288' $DRIVER 2>/dev/null || { echo "T1288_INPUT the driver $DRIVER is not ready"; exit 3; }
bytes() { case $1 in ap-d) echo $((124 * 1152 * 1344)) ;; mp-d) echo $((158 * 960 * 1152)) ;; *) echo $((158 * 1152 * 1344)) ;; esac; }  # a clip's lossless size
todo=
for t in ${PLAN//,/ }; do
  [ -s $O/$LABEL-$t-s44.json ] && [ "$(stat -c %s $O/$LABEL-$t-s44.yuv 2>/dev/null)" = $(bytes $t) ] || todo="$todo $t"
done
[ -n "$todo" ] || { echo "T1288 $LABEL: every clip of $PLAN is kept already, nothing rendered"; exit 0; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $Q/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1288_COMMIT=$want
export HOME=$O/home T1288_DEADLINE=$((START + BUDGET - 40)) T1288_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
trap 'echo "$T1288_JOB $LABEL $(( $(date +%s) - START ))" >> $Q/out/boxtime.txt' EXIT  # this job's seconds on the box, for the 30-minute cap
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1288_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" adapter "$T1288_ADAPTER" load_switches "$SW"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1288_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1288 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1288 $LABEL: ok"; exit 0; fi
  echo "T1288 $LABEL: the test passed but not every plan clip is kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1288 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1288 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1288_PYTEST_FAIL $LABEL rc=$prc"; exit 6
