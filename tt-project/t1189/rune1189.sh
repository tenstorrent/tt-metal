#!/bin/bash
# rune1189.sh <commit> lx.e <budget s, at most 570>|check <plan>
# One blx04 broker job of task #1189 on the corrected fix head: one model load, the plan's clips (drive_e1189.py: LightX2V on base H3, 4 forwards,
# 448x256, 124 frames, the text clip c4 seed 42 and the hedgehog start-frame clip ex4 seed 44 from the start noise of
# the authors' CPU references, the host time embedding off and on, the authors' saved states set before forwards 2-4),
# kept in /home/smarton/fasth3/data/t1189/out/lx.e/. From run1189.sh (job 335's script, which stays as it ran).
# The tree is the corrected fix head (task 1161's four commits on ltx-rt b6a77fd244e6): tree <commit>
# (data/t1189/tree-<sha12>, a git archive made by prepb1189.sh) on the build of worktrees/t1140-land (the change is
# Python only). The switches are those of job 335 and of task #1161's job 301, every speed default of ours switched back: Sol-Attn off, no low-res first forwards, accurate matmul mode with QKV / FF-up / SDPA matmuls
# hifi4, step cache off, AdaLN precompute off, VAE decoder matmuls HiFi4; and MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1,
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1, MINIMAX_H3_PROMPT_REUSE=0. MINIMAX_H3_HOST_TEMB is unset at the load (the driver
# sets it per request). The VAE encoder runs float32 (this tree's default). The weight caches (data/t1189/dit_cache-tip, links to the
# leaves tt-project/t1189/LEAVES.txt names) and the kernel cache (data/t1189/jit-tip, a copy) are this task's own.
# The driver is copied into the tree as an extra test file and removed again.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1189; S=/home/smarton/fasth3/data/t1124; D=$P/t1189
M=/home/smarton/models/minimax-h3; A=/home/smarton/models/lightx2v-h3-turbo
die() { echo "T1189_INPUT $*"; exit 3; }
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1189_INPUT budget $BUDGET over 570"; exit 2; }
[ "$LABEL" = lx.e ] || { echo "T1189_INPUT unknown label $LABEL"; exit 2; }
ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
LEAF=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0
source /home/smarton/fasth3/tt-metal/python_env/bin/activate || die "no python_env"
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*'); do unset "$v"; done
NEED="$D/drive_e1189.py $S/c4-prompt.txt $S/ex4-prompt.txt $S/ex4-first-448x256.png $S/ref-ex4-lx/noise-video.pt $S/ref-ex4-lx/noise-audio.pt $S/ref-ex4-lx/noise-condition.pt $S/ref-ex4-lx/forward03.pt $S/ref-r3/forward03.pt $S/ref-r3/text-state.pt $S/ref-r3/noise-video.pt $S/ref-r3/noise-audio.pt $ADAPTER
  $M/transformer/diffusion_pytorch_model.safetensors.index.json $M/text_encoder $M/vae $M/audio_vae $M/tokenizer"
mkdir -p $R/tmp || die "cannot write under $R"
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build 2>/dev/null); W=$R/tree-${SHA:0:12}; E=$R/dit_cache-tip/minimax-h3
[ "$(cat $W/COMMIT 2>/dev/null)" = "$SHA" ] || die "no tree of $SHA at $W"
[ -n "$BUILD" ] || die "no build commit of worktrees/t1140-land"
[ "$(cat $W/BUILD.wt 2>/dev/null)" = "$B" ] || die "the tree at $W was not checked against the build of $B"
git -C $B diff --quiet "$SHA" -- ttnn tt_metal || die "the build worktree's ttnn or tt_metal differs from $SHA"
git -C $B diff --quiet "$BUILD" "$SHA" -- ttnn tt_metal || die "the build $BUILD differs from $SHA in ttnn or tt_metal"
export TT_METAL_CACHE=$R/jit-tip MINIMAX_H3_MODEL_PATH=$M TT_DIT_CACHE_DIR=$R/dit_cache-tip
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_PROMPT_REUSE=0
export H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 \
  MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 \
  H3_VAE_DECODER_MM_FIDELITY=HiFi4
NEED="$NEED $TT_METAL_CACHE $E/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP
  $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1"
[ -z "$(find $R/dit_cache-tip -xtype l 2>/dev/null | head -1)" ] || die "a broken link under $R/dit_cache-tip"
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
for f in $NEED $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so; do [ -e "$f" ] || die "missing $f"; done
O=$R/out/$LABEL
export T1189_ROOT=$O T1189_LABEL=$LABEL T1189_SHA=$SHA T1189_PLAN=$PLAN
DRIVER=$D/drive_e1189.py; TESTS=$W/models/tt_dit/tests/models/minimax_h3
if [ "$BUDGET" = check ]; then echo "T1189 check ok: $LABEL on tree $SHA, plan $PLAN"; exit 0; fi
if [ "${T1189_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$TESTS/drive_t1189_collect_${LABEL/./}.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1189_ROOT=$R/tmp/collect T1189_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider -s --collect-only "$DRV" -k test_t1189) || rc=$?
  rm -f $DRV; exit $rc
fi
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home; cd $O || exit 3
rm -f $O/stopped $O/done
export HOME=$O/home T1189_DEADLINE=$((START + BUDGET - 40)) T1189_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1189_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" \
  switches "$(env | grep -E '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_)' | sort | tr '\n' ' ')"
DRV=$TESTS/drive_t1189_job_${LABEL/./}.py
cp $DRIVER $DRV || die "cannot copy the driver"
trap 'rm -f $DRV' EXIT
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1189 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
# pytest's own summary line only: the loader's log says "0 failed" on a clean load
SUM=$(grep -aE '^=+ .* in [0-9.]+s' run.last.log | tail -1)
if [ $prc = 0 ] && echo "$SUM" | grep -qE '(^|[^0-9])1 passed' && ! echo "$SUM" | grep -qE '[0-9]+ (failed|errors?|skipped)'; then
  if [ -e $O/done ]; then echo "T1189 $LABEL: ok"; exit 0; fi
  echo "T1189 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
fi
cut=0; grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && echo "$SUM" | grep -qE '(^|[^0-9])1 failed' && ! echo "$SUM" | grep -qE '[0-9]+ errors?' && cut=1
if [ $cut = 1 ] || [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1189 $LABEL: stopped by the clock or a signal (rc $prc, cut by pytest's timeout $cut): resumable"; exit 7
fi
echo "T1189_PYTEST_FAIL $LABEL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|T1189_INPUT' run.last.log | head -1 | cut -c1-300)"; exit 6
