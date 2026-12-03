#!/bin/bash
# Task #1177, step 3, one blx04 broker job from the tt-metal main build (worktrees/t1108-main): one model load,
# Sulphur 3's folder copy + LightX2V at 1344x768, the hedgehog start frame (case ex4), seed 44 (drive_main1177.py).
#   runm1177.sh <main commit> [budget seconds, default 570 | check]
# From tt-project/t1160/runm1160.sh and tt-project/t1140/run1140e.sh. No file of main's is edited: the driver is
# copied in as an extra test file and removed again. Kernels: $R/jit-main (a copy of task 1151's main cache).
# Converted leaves of #1060 and #1108 are read through links, never a transformer leaf: main's cache key names the
# adapter, not the base model, so the transformer leaf here is our own real folder, written by the first job.
# Ends by itself before the 600 s job limit.
# Exit 0 = the clip is there; 7 = out of time, the next job goes on; 3 = an input is missing; else the pytest code.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1177; D=$(cd "$(dirname "$0")" && pwd)
W=$P/worktrees/t1108-main; C60=/home/smarton/fasth3/data/t1060/dit_cache/minimax-h3; C08=/home/smarton/fasth3/data/t1108/dit_cache/minimax-h3
SHA=${1:?commit}; BUDGET=${2:-570}; START=$(date +%s); LABEL=s3lx.e
die() { echo "T1177 main: $*"; echo "T1177_EXIT=3"; exit 3; }
T=$P/t1108
[ "$(cat $T/build1108.done 2>/dev/null)" = 0 ] || die "the build of $W is not done clean"
[ "$(cat $T/COMMIT.build 2>/dev/null)" = "$SHA" ] || die "the build is of $(cat $T/COMMIT.build 2>/dev/null), not $SHA"
[ "$(git -C $W rev-parse HEAD)" = "$SHA" ] || die "$W is not at $SHA"
[ -z "$(git -C $W status --porcelain --untracked-files=no -- models ttnn tt_metal)" ] || die "$W has edits under models, ttnn or tt_metal"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate || die "no python_env"
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit-main
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*'); do unset "$v"; done
M=/home/smarton/models/sulphur-3/h3-layout; A=/home/smarton/models/lightx2v-h3-turbo
export MINIMAX_H3_MODEL_PATH=$M TT_DIT_CACHE_DIR=$R/dit_cache-main-s3lx
NEED="$W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $D/drive_main1177.py $R/frames/ex4-first.png $R/cases.json
  $M/SOURCE.json $M/transformer/diffusion_pytorch_model.safetensors.index.json $M/text_encoder $M/vae $M/audio_vae $M/tokenizer
  $A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
  $C60/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP/cache_dict.json"
for f in $NEED; do [ -e "$f" ] || die "missing $f"; done
mkdir -p $R/tmp $R/jit-main $R/out $TT_DIT_CACHE_DIR/minimax-h3 || die "cannot write under $R"
# the converted leaves the folder copy shares with base H3 (text encoder, VAE, audio: the same files), through links
for leaf in $C60/* $C08/vae_encoder_*; do
  [ -d "$leaf" ] || continue
  case $(basename $leaf) in transformer*) continue ;; esac
  [ -e "$TT_DIT_CACHE_DIR/minimax-h3/$(basename $leaf)" ] || ln -s "$leaf" "$TT_DIT_CACHE_DIR/minimax-h3/$(basename $leaf)" || die "cannot link $leaf"
done
for leaf in $TT_DIT_CACHE_DIR/minimax-h3/transformer*; do [ ! -L "$leaf" ] || die "$leaf is a link: a transformer leaf here must be our own"; done
O=$R/out/$LABEL
export T1177_FRAME=$R/frames/ex4-first.png T1177_CASES=$R/cases.json T1177_NOISE=3cf73970d8b8d41b
if [ "${T1177_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_main1177_collect.py
  cp $D/drive_main1177.py $DRV; rc=0
  (cd $R/tmp && T1177_ROOT=$R/tmp/collect-main T1177_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1177) || rc=$?
  rm -f $DRV; exit $rc
fi
if [ "$BUDGET" = check ]; then echo "T1177 main: inputs ok for $LABEL at ${SHA:0:12}, start noise to match $T1177_NOISE, kernels $(ls $TT_METAL_CACHE | wc -l) entries, own transformer leaf $(ls -d $TT_DIT_CACHE_DIR/minimax-h3/transformer* 2>/dev/null | grep -c .)"; exit 0; fi
mkdir -p $O || die "cannot write $O"
rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home; cd $OUT || die "no $OUT"
END=$((START + BUDGET))
export HOME=$OUT/home T1177_ROOT=$O T1177_SHA=$SHA T1177_DEADLINE=$((END - 30))
export T1177_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_main1177_job.py
cp $D/drive_main1177.py $DRV || die "cannot copy the driver"
trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "T1177 main: $LABEL from ${SHA:0:12}, $left s left, job ${T1177_JOB:-none}, $(date '+%F %T %Z')"
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1177 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
ok=0; grep -aqE '(^|[^0-9])1 passed' run.last.log && ! grep -aqE '[0-9]+ (failed|error|skipped)' run.last.log && [ $prc = 0 ] && ok=1
echo "T1177 main: pytest rc $prc ok $ok clips $(ls $O/*.json 2>/dev/null | grep -c .) done $([ -e $O/done ] && echo yes || echo no) stopped $(cat $O/stopped 2>/dev/null | cut -c1-160)"
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1177_EXIT=0"; exit 0; fi
# pytest's own timeout cutting the one test is out of time too (the leaf write or the first clip's kernels ran long;
# what a job wrote stays on disk, so the next job goes on from there)
cut=0; grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log && cut=1
if [ $ok = 1 ] || [ $cut = 1 ] || [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then echo "T1177_EXIT=7 (pytest rc $prc, cut by its timeout $cut)"; exit 7; fi
echo "T1177_PYTEST_FAIL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|T1177 main:' run.last.log | head -1 | cut -c1-300)"
[ $prc != 0 ] || prc=6
echo "T1177_EXIT=$prc"; exit $prc
