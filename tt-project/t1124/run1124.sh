#!/bin/bash
# run1124.sh <commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1124: one model load, the plan's clips (drive_t1124.py: 448x256, 124 frames, the
# start noise of the CPU reference), kept in out/<label>/ as lossless yuv420p frames + waveform + record json.
# Labels (model hf = HyperFlow 8 forwards, lx = LightX2V 4 forwards):
#   hf.e lx.e  tt-metal main as built by task 1108 (worktrees/t1108-main at <commit>). No file of main's is edited and
#              no ltx-rt switch reaches it. Task 1060's converted leaves are read through links of this task's own; a
#              transformer with no leaf (HyperFlow) is converted in memory. JIT cache: jit-main.
#   hf.s lx.s  ltx-rt tree <commit> (tree-<sha12>, a git archive) on the build of worktrees/t889: tree defaults.
#   hf.d lx.d  the same tree with every speed default of ours switched back: Sol-Attn off (full attention on every
#              forward), no low-res first forwards, accurate matmul mode with QKV / FF-up / SDPA matmuls hifi4, step
#              cache off, AdaLN precompute off, VAE decoder matmuls HiFi4.
# Set for s and d alike (not serving defaults; they let one job render this size): MINIMAX_H3_DYNAMIC_LENGTH=0,
# LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1, MINIMAX_H3_PROMPT_REUSE=0.
# The driver is copied into the tree as an extra test file and removed again.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
# 00:18 PST 12-02: the shift-12 clips are dropped (the vendor names shift 6 for the v1.3 file); a launcher started earlier still lists them.
novs12() { echo "$1" | tr "," "\n" | grep -v -- "-vs12\$" | paste -sd, -; }; PLAN=$(novs12 "$PLAN"); OPT=$(novs12 "$OPT")
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1124; D=$P/t1124
M=/home/smarton/models/minimax-h3; A=/home/smarton/models/lightx2v-h3-turbo
die() { echo "T1124_INPUT $*"; exit 3; }
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1124_INPUT budget $BUDGET over 570"; exit 2; }
case $LABEL in hf.[esd]) ADAPTER=$A/minimax_h3_hyperflow_8step_v1.0.safetensors
    LEAF=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 ;;
  lx.[esd]) ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
    LEAF=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 ;;
  *) echo "T1124_INPUT unknown label $LABEL"; exit 2 ;; esac
source /home/smarton/fasth3/tt-metal/python_env/bin/activate || die "no python_env"
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*'); do unset "$v"; done
NEED="$D/drive_t1124.py $R/c4-prompt.txt $R/ex4-prompt.txt $R/ex4-first-448x256.png $ADAPTER
  $M/transformer/diffusion_pytorch_model.safetensors.index.json $M/text_encoder $M/vae $M/audio_vae $M/tokenizer"
mkdir -p $R/tmp || die "cannot write under $R"
case $LABEL in
*.e)
  T=$P/t1108; W=$P/worktrees/t1108-main; B=$W; C60=/home/smarton/fasth3/data/t1060/dit_cache/minimax-h3; WHAT="tt-metal main"
  [ "$(cat $T/build1108.done 2>/dev/null)" = 0 ] || die "the build of $W is not done clean"
  [ "$(cat $T/COMMIT.build 2>/dev/null)" = "$SHA" ] || die "the build is of $(cat $T/COMMIT.build 2>/dev/null), not $SHA"
  [ "$(git -C $W rev-parse HEAD)" = "$SHA" ] || die "$W is not at $SHA"
  [ -z "$(git -C $W status --porcelain --untracked-files=no -- models ttnn tt_metal)" ] || die "$W has edits under models, ttnn or tt_metal"
  export TT_METAL_CACHE=$R/jit-main MINIMAX_H3_MODEL_PATH=$M TT_DIT_CACHE_DIR=$R/dit_cache-main
  NEED="$NEED $C60/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP/cache_dict.json"
  mkdir -p $R/jit-main $R/dit_cache-main/minimax-h3 || die "cannot write under $R"
  for leaf in $C60/*; do  # task 1060's converted leaves (main's pipeline code), read through links
    [ -d "$leaf" ] || continue
    [ -e "$R/dit_cache-main/minimax-h3/$(basename $leaf)" ] || ln -s "$leaf" "$R/dit_cache-main/minimax-h3/$(basename $leaf)" || die "cannot link $leaf"
  done ;;
*)
  B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build 2>/dev/null); W=$R/tree-${SHA:0:12}; E=$R/dit_cache/minimax-h3; WHAT="ltx-rt"
  [ "$(cat $W/COMMIT 2>/dev/null)" = "$SHA" ] || die "no tree of $SHA at $W"
  [ -n "$BUILD" ] || die "no build commit of worktrees/t889"
  git -C $B diff --quiet "$SHA" -- ttnn tt_metal || die "the build worktree's ttnn or tt_metal differs from $SHA"
  git -C $B diff --quiet "$BUILD" "$SHA" -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || die "the build $BUILD differs from $SHA outside the kernels"
  export TT_METAL_CACHE=$R/jit MINIMAX_H3_MODEL_PATH=$M TT_DIT_CACHE_DIR=$R/dit_cache
  export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_PROMPT_REUSE=0
  case $LABEL in *.d) export H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 \
    MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 \
    H3_VAE_DECODER_MM_FIDELITY=HiFi4 ;; esac
  NEED="$NEED $TT_METAL_CACHE $E/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP
    $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32
    $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7"
  [ -z "$(find $R/dit_cache -xtype l 2>/dev/null | head -1)" ] || die "a broken link under $R/dit_cache" ;;
esac
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
for f in $NEED $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so; do [ -e "$f" ] || die "missing $f"; done
O=$R/out/$LABEL
export T1124_ROOT=$O T1124_LABEL=$LABEL T1124_SHA=$SHA T1124_PLAN=$PLAN T1124_OPT=$OPT
DRIVER=$D/drive_t1124.py; TESTS=$W/models/tt_dit/tests/models/minimax_h3
if [ "$BUDGET" = check ]; then echo "T1124 check ok: $LABEL on $WHAT $SHA, plan $PLAN, optional ${OPT:-none}"; exit 0; fi
if [ "${T1124_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$TESTS/drive_t1124_collect_${LABEL/./}.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1124_ROOT=$R/tmp/collect T1124_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1124) || rc=$?
  rm -f $DRV; exit $rc
fi
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home; cd $O || exit 3
rm -f $O/stopped $O/done
export HOME=$O/home T1124_DEADLINE=$((START + BUDGET - 40)) T1124_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1124_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" \
  switches "$(env | grep -E '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_)' | sort | tr '\n' ' ')"
DRV=$TESTS/drive_t1124_job_${LABEL/./}.py
cp $DRIVER $DRV || die "cannot copy the driver"
trap 'rm -f $DRV' EXIT
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1124 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
# pytest's own summary line only: the loader's log says "0 failed" on a clean load (job 114 was read as failed by it)
SUM=$(grep -aE '^=+ .* in [0-9.]+s' run.last.log | tail -1)
if [ $prc = 0 ] && echo "$SUM" | grep -qE '(^|[^0-9])1 passed' && ! echo "$SUM" | grep -qE '[0-9]+ (failed|errors?|skipped)'; then
  if [ -e $O/done ]; then echo "T1124 $LABEL: ok"; exit 0; fi
  echo "T1124 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
fi
# pytest's own timeout cutting the one test is out of time too (task 1108, job 007: cut while kernels compiled; what a
# job compiles stays in the JIT cache, so the next job goes on from there)
cut=0; grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && echo "$SUM" | grep -qE '(^|[^0-9])1 failed' && ! echo "$SUM" | grep -qE '[0-9]+ errors?' && cut=1
if [ $cut = 1 ] || [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1124 $LABEL: stopped by the clock or a signal (rc $prc, cut by pytest's timeout $cut): resumable"; exit 7
fi
echo "T1124_PYTEST_FAIL $LABEL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|T1124_INPUT' run.last.log | head -1 | cut -c1-300)"; exit 6
