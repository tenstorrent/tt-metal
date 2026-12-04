#!/bin/bash
# run1306.sh <ltx-rt commit> pin|pin2|brk <budget s, at most 570>|check <plan: clip tokens, comma separated> [<extra tokens>]
# Task #1306: job 643's tree and settings (label pin of task 1305's run1305.sh), plan cpu-both, with forward 1's input to
# block 0 and each block's output read to the host (T1306_BLOCKS, drive_t1306.py class Blocks). Label pin2 = the same
# settings in its own output folder, for the second and last job: it renders the request again and keeps the blocks the
# first job left out (the blocks folder is shared; a block on disk is not read again). The CPU reference's rows and
# picture latents are task 1305's files, read in place.
# One blx04 broker job of task #1306 on the ltx-rt tree copy: one model load, then the plan's clips (drive_t1306.py), kept
# as lossless yuv420p frames. Task 1288's run1288.sh with its two arms renamed and changed as said here. chain1306.sh submits it.
#  pin  (job A): blx04 job 562's request again (ltx-rt set like tt-metal main, the pipeline built with job 514's kwargs,
#       T1306_MAIN=1) with MINIMAX_H3_AGMM_MODE unset, so the tree takes its own default matmul pins; the rest as job 562:
#       environment = job 514's (MINIMAX_H3_MODEL_PATH and TT_DIT_CACHE_DIR only: no LTX_TRACED, no
#       MINIMAX_H3_WARMUP_SKIP_DECODE_WARM, no MINIMAX_H3_DYNAMIC_LENGTH) plus the other 'set like main' switches of
#       t1257/NOTES.md. Plan fp-d = job 514's request (1344x768 x 158, seed 44) with the stage saves.
#  brk  (job B): job 477's and job 561's load line unchanged (MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1,
#       MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1, MINIMAX_H3_LOWRES_STEPS=0, H3_SOL_ATTN=1 with every forward dense per request).
#       Plan bm-d = ex4's two pictures plain at 1344x768 x 141 frames (42 latent frames), seed 44, shifts 12 / 3.
#       Extra tokens, rendered only while time is left: bl-e, ap-e, bm-e = seed 45 at 158, 124 and 141 frames.
# The transformer's converted weights: task 1275's leaf (links); the driver refuses to convert or write on a miss.
# The tree copy is read in place; the driver is copied into its tests folder for the run and removed at the end.
# exit: 0 every plan clip is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1275; Q=/home/smarton/fasth3/data/t1306; C5=/home/smarton/fasth3/data/t1305/cpu; D=$P/t1306  # R: 1275's inputs, read in place; Q: this task's outputs
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
case $LABEL in pin | pin2 | brk) ;; *) echo "T1306_INPUT this runner renders labels pin, pin2 and brk (got $LABEL)"; exit 2 ;; esac
for t in ${PLAN//,/ } ${OPT//,/ }; do
  case $LABEL:$t in brk:bm-d | brk:bl-e | brk:ap-e | brk:bm-e | pin:fp-d | pin:twin | pin:cpu-text | pin:cpu-both | pin2:cpu-both) ;; *) echo "T1306_INPUT no clip token $t for $LABEL"; exit 2 ;; esac
done
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1306_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1306_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1306_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1306_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1306_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_|T1306_)[A-Za-z0-9_]*'); do [ "$v" = T1306_COLLECT ] || unset "$v"; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$R/dit_cache
if [ $LABEL = brk ]; then  # job 477's load line (run1227.sh), unchanged
  export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
  export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=1 T1306_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN
else  # job 562's: job 514's environment plus the 'set like main' switches (t1257/NOTES.md lines 24-26), without MINIMAX_H3_AGMM_MODE
  export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 \
    H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 H3_VAE_ENCODER_BF16=1 T1306_MAIN=1
  export T1306_SET=MINIMAX_H3_QKV_MM_FIDELITY,MINIMAX_H3_FF_UP_MM_FIDELITY,MINIMAX_H3_SDPA_MM_FIDELITY,H3_SOL_ATTN,MINIMAX_H3_LOWRES_STEPS,MINIMAX_H3_STEP_CACHE,MINIMAX_H3_ADALN_PRECOMPUTE,H3_VAE_ENCODER_BF16
fi
export T1306_ADAPTER=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
E=$TT_DIT_CACHE_DIR/minimax-h3
LX=transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0
DST=$E/$LX/TP4_0_SP8_1_mesh4x8_bf16  # this task's own leaf (links to the tensor files jobs 477 and 514 read)
[ "$(ls $DST/*.tensorbin 2>/dev/null | wc -l)" = 534 ] || { echo "T1306_INPUT the leaf $DST does not hold 534 tensor files"; exit 3; }
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, job 477's
[ $LABEL = brk ] || ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44  # job 562's bf16 encoder leaf (on disk since job 540)
O=$Q/out/$LABEL
export T1306_ROOT=$O T1306_LABEL=$LABEL T1306_CASES=$R/cases.json T1306_PLAN=$PLAN T1306_OPT=$OPT T1306_CPU_DIR=$C5 T1306_BLOCKS=$Q/blocks/dev
for f in $T1306_ADAPTER $DST/cache_dict.json $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer_ref \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $T1306_CASES $R/frames/ex4-first.png $R/frames/ex4-last.png $R/frames/ex4h-first.png $R/frames/ex4h-last.png \
  $C5/cpu-prompt.npy $C5/cpu-tags.npy $C5/cpu-enc.npy $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1306_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1306_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
SW="$(env | grep -E '^(H3_|MINIMAX_H3_|LTX_|TT_DIT_)' | sort | tr '\n' ' ')"
DRIVER=$D/drive_t1306.py
HC=$(cut -d' ' -f1 $D/drive_t1306.sha256 2>/dev/null)  # written by hostcheck1306.sh when the host check of this very file passes
[ -n "$HC" ] && [ "$(sha256sum $DRIVER | cut -d' ' -f1)" = "$HC" ] || { echo "T1306_INPUT $DRIVER is not the file the host check passed (${HC:-no record}): run hostcheck1306.sh"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1306 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, adapter $T1306_ADAPTER, driver sha256 ${HC:0:16} (host-checked), load switches $SW"; exit 0; }
if [ "${T1306_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1306_${LABEL}_collect.py
  mkdir -p $Q/tmp; cp $DRIVER $DRV; rc=0
  (cd $Q/tmp && T1306_ROOT=$Q/tmp/collect T1306_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1306) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1306' $DRIVER 2>/dev/null || { echo "T1306_INPUT the driver $DRIVER is not ready"; exit 3; }
bytes() { case $1 in ap-e) echo $((124 * 1152 * 1344)) ;; bm-d | bm-e) echo $((141 * 1152 * 1344)) ;; *) echo $((158 * 1152 * 1344)) ;; esac; }  # a clip's lossless size
seed() { case $1 in *-e) echo 45 ;; *) echo 44 ;; esac; }
todo=
for t in ${PLAN//,/ }; do
  [ -s $O/$LABEL-$t-s$(seed $t).json ] && [ "$(stat -c %s $O/$LABEL-$t-s$(seed $t).yuv 2>/dev/null)" = $(bytes $t) ] || todo="$todo $t"
done
[ -n "$todo" ] || { echo "T1306 $LABEL: every clip of $PLAN is kept already, nothing rendered"; exit 0; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $Q/tmp $T1306_BLOCKS; cd $O || exit 3
rm -f $O/stopped $O/done
export T1306_COMMIT=$want
export HOME=$O/home T1306_DEADLINE=$((START + BUDGET - 40)) T1306_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1306_${LABEL}_job.py
trap 'rm -f "$DRV"; echo "$T1306_JOB $LABEL $(( $(date +%s) - START ))" >> $Q/out/boxtime.txt' EXIT  # the driver copy leaves the tree; this job's seconds on the box, for the 20-minute cap
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1306_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" extra "$OPT" adapter "$T1306_ADAPTER" load_switches "$SW"
cp $DRIVER $DRV
[ "$(sha256sum "$DRV" | cut -d' ' -f1)" = "$HC" ] || { echo "T1306_INPUT the staged copy $DRV differs from the host-checked driver ($HC)"; exit 3; }
echo "T1306 staged driver sha256 $HC: equal to the host-checked file"
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1306 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1306 $LABEL: ok"; exit 0; fi
  echo "T1306 $LABEL: the test passed but not every plan clip is kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1306 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1306 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1306_PYTEST_FAIL $LABEL rc=$prc"; exit 6
