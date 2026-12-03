#!/bin/bash
# t1200: one blx04 broker job of drive_tw1200.py: Sulphur 3's folder copy + HyperFlow at 8 forwards, one model load,
# the latents after every forward kept as .npy. Nothing is written to a weight cache (the driver's loader refuses).
#   runtw1200.sh <commit> <budget s, at most 570 | check> <variant>
#   twm  tt-metal main, 448x256, 22 frames, from the authors' CPU run's start noise ($R/ref/ex4-s44-f22/noise-*.npy)
#   two  our branch, every switchable change off, the same size and noise
#   ffm  tt-metal main, 1344x768, 243 frames, job 226's start noise (first-forward compare)
#   ffo  our branch set like main wherever a switch exists, the same size and noise
# Exit: 0 kept, 7 out of time (resumable: the next job goes on with warm kernels), 3 an input is missing, else failed.
# T1200_COLLECT=1: CPU only, the driver's imports and names on that tree, no device opened.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1200; D=$P/t1200
SHA=${1:?commit}; BUDGET=${2:-570}; VAR=${3:?variant}; START=$(date +%s); LABEL=s3hf.$VAR
die() { echo "T1200 $VAR: $*"; echo "T1200_EXIT=3"; exit 3; }
case $VAR in
  twm|ffm) SIDE=main ;;
  two) SIDE=ours; DYN=0; AGMM=accurate; FID=hifi4; VAEDEC=HiFi4 ;;
  ffo) SIDE=ours; DYN=1; AGMM=balanced; FID=hifi2; VAEDEC= ;;
  *) echo "T1200: no variant '$VAR'"; exit 2 ;;
esac
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1200 $VAR: budget $BUDGET over 570 s"; exit 2; }
M=/home/smarton/models/sulphur-3/h3-layout; A=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
LEAFNAME=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0
REF=$R/ref/ex4-s44-f22
if [ $SIDE = main ]; then
  B=; why=
  for cand in "$P/worktrees/t1200-main $D/build1200.done $D/COMMIT.main-build" "$P/worktrees/t1205-main $P/t1205/build1205.done $P/t1205/COMMIT.build"; do
    set -- $cand; w=$1; done_f=$2; commit_f=$3
    if [ "$(cat $done_f 2>/dev/null)" != 0 ]; then why="$why $(basename $w): build not done clean;"
    elif [ "$(cat $commit_f 2>/dev/null)" != "$SHA" ]; then why="$why $(basename $w): built at $(cat $commit_f 2>/dev/null | cut -c1-12);"
    elif [ "$(git -C $w rev-parse HEAD 2>/dev/null)" != "$SHA" ]; then why="$why $(basename $w): not at ${SHA:0:12};"
    elif [ -n "$(git -C $w status --porcelain --untracked-files=no -- models ttnn tt_metal)" ]; then why="$why $(basename $w): edits under models, ttnn or tt_metal;"
    elif [ ! -e $w/ttnn/ttnn/_ttnn.so ] || [ ! -e $w/build_Release/lib/_ttnncpp.so ]; then why="$why $(basename $w): no libraries;"
    else B=$w; break; fi
  done
  [ -n "$B" ] || die "no clean build of main ${SHA:0:12}:$why"
  W=$R/tree-main-${SHA:0:12}
  [ "$(cat $W/COMMIT 2>/dev/null)" = "$SHA" ] || die "no copy of main's tree at $W"
  JIT=$R/jit-main; CACHE=$R/dit_cache-main-s3hf
else
  B=$P/worktrees/t1140-land; BUILD=$(cat $D/COMMIT.build 2>/dev/null); W=$R/tree-${SHA:0:12}
  want=$(cat $W/COMMIT 2>/dev/null)
  [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || die "no copy of our tree at $W"
  [ -n "$BUILD" ] || die "no $D/COMMIT.build"
  git -C $B diff --quiet $want -- ttnn tt_metal || die "the build worktree $B differs from $want under ttnn or tt_metal"
  git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || die "the build ($BUILD) is not of $want"
  [ -e $B/ttnn/ttnn/_ttnn.so ] && [ -e $B/build_Release/lib/_ttnncpp.so ] || die "no libraries in $B"
  JIT=$R/jit-ours; CACHE=$R/dit_cache-ours-s3hf
fi
source /home/smarton/fasth3/tt-metal/python_env/bin/activate || die "no python_env"
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*'); do unset "$v"; done
export MINIMAX_H3_MODEL_PATH=$M TT_DIT_CACHE_DIR=$CACHE
unset T1200_REQ_ENV
if [ $SIDE = ours ]; then
  export MINIMAX_H3_DYNAMIC_LENGTH=$DYN LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 H3_VAE_ENCODER_BF16=1
  export MINIMAX_H3_AGMM_MODE=$AGMM MINIMAX_H3_QKV_MM_FIDELITY=$FID MINIMAX_H3_FF_UP_MM_FIDELITY=$FID \
    MINIMAX_H3_SDPA_MM_FIDELITY=$FID MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0
  [ -z "$VAEDEC" ] || export H3_VAE_DECODER_MM_FIDELITY=$VAEDEC
  export T1200_REQ_ENV='{"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}'  # read per request: the driver sets them around it
fi
E=$CACHE/minimax-h3; LEAF=$E/$LEAFNAME/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
case $VAR in tw*) IMG=/home/smarton/fasth3/data/t1124/ex4-first-448x256.png ;; *) IMG=$R/frames/ex4-first.png ;; esac
NEED="$W/pytest.ini $W/models/tt_dit/tests/models/minimax_h3 $D/drive_tw1200.py $IMG $R/cases.json $A
  $M/SOURCE.json $M/transformer/diffusion_pytorch_model.safetensors.index.json $M/text_encoder $M/vae $M/audio_vae $M/tokenizer
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP/cache_dict.json $JIT"
if [ "${T1200_COLLECT:-}" != 1 ]; then  # the CPU-only collect needs neither the leaf nor the reference's noise
  NEED="$NEED $LEAF"
  case $VAR in tw*) NEED="$NEED $REF/noise-video.npy $REF/noise-audio.npy" ;; esac
fi
for f in $NEED; do [ -e "$f" ] || die "missing $f"; done
[ -z "$(find $CACHE -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || die "broken link under $CACHE"
# the transformer leaf every arm reads is this task's own folder (main's leaf job wrote it; ours reads it through a link)
real=$(readlink -f $E/$LEAFNAME 2>/dev/null)
[ "${T1200_COLLECT:-}" = 1 ] || case $real in $R/dit_cache-main-s3hf/minimax-h3/$LEAFNAME) ;; *) die "the transformer leaf is not this task's own: $real" ;; esac
mkdir -p $R/tmp $R/out || die "cannot write under $R"
SW="$(env | grep -E '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_|T1200_REQ_ENV)' | sort | tr '\n' ' ')"
if [ "${T1200_COLLECT:-}" = 1 ]; then
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_tw1200_${VAR}_collect.py
  cp $D/drive_tw1200.py $DRV; rc=0
  (cd $R/tmp && T1200_LABEL=$LABEL T1200_ROOT=$R/tmp/collect-tw T1200_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1200) || rc=$?
  rm -f $DRV; exit $rc
fi
if [ "$BUDGET" = check ]; then echo "T1200 $VAR: inputs ok for $LABEL at ${SHA:0:12} ($SIDE, build $(basename $B)), kernels $(ls $JIT | wc -l) entries, leaf $real, switches $SW"; exit 0; fi
O=$R/out/$LABEL; OUT=$O/batch
mkdir -p $OUT/home || die "cannot write $O"
rm -f $O/done $O/stopped
cd $OUT || die "no $OUT"
END=$((START + BUDGET))
export HOME=$OUT/home T1200_ROOT=$O T1200_LABEL=$LABEL T1200_SHA=$SHA T1200_DEADLINE=$((END - 30)) T1200_REF=$REF
export T1200_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_tw1200_${VAR}_job.py
cp $D/drive_tw1200.py $DRV || die "cannot copy the driver"
trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "T1200 $VAR: $LABEL from ${SHA:0:12} ($SIDE, build $(basename $B)), $left s left, job ${T1200_JOB:-none}, $(date '+%F %T %Z')"
echo "T1200 $VAR: switches $SW"
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1200 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
# only pytest's own summary line counts: ltx-rt's cache load prints 'split load ... 0 failed' (blx04 job 475 exited 6 on it)
sumline=$(grep -aE '^=+ .*(passed|failed|error|skipped|no tests ran).* =+$' run.last.log | tail -1)
ok=0; echo "$sumline" | grep -qE '(^|[^0-9])1 passed' && ! echo "$sumline" | grep -qE '[0-9]+ (failed|errors?|skipped)' && [ $prc = 0 ] && ok=1
echo "T1200 $VAR: pytest rc $prc ok $ok records $(ls $O/*.json 2>/dev/null | grep -c .) states $(ls $O/*.fwd??.npy 2>/dev/null | grep -c .) done $([ -e $O/done ] && echo yes || echo no) stopped $(cat $O/stopped 2>/dev/null | cut -c1-160)"
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1200_EXIT=0"; exit 0; fi
# pytest's own timeout cutting the one test is out of time too (new kernels compiled long; they stay in $JIT)
cut=0; grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log && cut=1
if [ $ok = 1 ] || [ $cut = 1 ] || [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then echo "T1200_EXIT=7 (pytest rc $prc, cut by its timeout $cut)"; exit 7; fi
echo "T1200_PYTEST_FAIL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|did not load as a cache hit' run.last.log | head -1 | cut -c1-300)"
[ $prc != 0 ] || prc=6
echo "T1200_EXIT=$prc"; exit $prc
