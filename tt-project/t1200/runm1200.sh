#!/bin/bash
# Task #1200, one blx04 broker job from a tt-metal main build: one model load of
# Sulphur 3's folder copy + HyperFlow at 8 forwards (drive_main1200.py).
#   runm1200.sh <main commit> [budget seconds, default 570 | check] [leaf | e42]
#   leaf  the job only loads: it converts the transformer and writes it as this task's own leaf, no clip (default)
#   e42   the second seed's clip: 1344x768, the hedgehog start frame (case ex4), seed 42, 10 s
# From tt-project/t1186/runm1186.sh (task 1186's main leg). The build (compiled libraries, kernel sources) is read
# from the first worktree at <main commit> that is built clean: this task's own (worktrees/t1200-main, build1200.sh),
# else task 1205's (worktrees/t1205-main; task 1108's, used until 12-02, is gone). Nothing is written there: python
# comes from this task's own copy of main's tree ($R/tree-main-<sha12>, prep1200.sh), where the driver is copied in
# as an extra test file and removed again. Kernels: $R/jit-main (a copy of task 1177's, itself a copy of task 1151's main cache).
# Converted leaves of #1060 and #1108 are read through links, never a transformer leaf: main's cache key names the
# adapter, not the base model, so the transformer leaf here is our own real folder, written by the first job.
# Ends by itself before the 600 s job limit.
# Exit 0 = the clip is there; 7 = out of time, the next job goes on; 3 = an input is missing; else the pytest code.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1200; D=$(cd "$(dirname "$0")" && pwd)
C60=/home/smarton/fasth3/data/t1060/dit_cache/minimax-h3; C08=/home/smarton/fasth3/data/t1108/dit_cache/minimax-h3
SHA=${1:?commit}; BUDGET=${2:-570}; START=$(date +%s); VAR=${3:-leaf}
case $VAR in
  leaf) LABEL=s3hf.leaf; SEED=44; LEAFONLY=1 ;;
  e42) LABEL=s3hf.e42; SEED=42; LEAFONLY= ;;
  *) echo "T1200 main: no variant '$VAR'"; echo "T1200_EXIT=2"; exit 2 ;;
esac
die() { echo "T1200 main: $*"; echo "T1200_EXIT=3"; exit 3; }
MB=; why=
for cand in "$P/worktrees/t1200-main $D/build1200.done $D/COMMIT.main-build" "$P/worktrees/t1205-main $P/t1205/build1205.done $P/t1205/COMMIT.build"; do
  set -- $cand; w=$1; done_f=$2; commit_f=$3
  if [ "$(cat $done_f 2>/dev/null)" != 0 ]; then why="$why $(basename $w): build not done clean;"
  elif [ "$(cat $commit_f 2>/dev/null)" != "$SHA" ]; then why="$why $(basename $w): built at $(cat $commit_f 2>/dev/null | cut -c1-12);"
  elif [ "$(git -C $w rev-parse HEAD 2>/dev/null)" != "$SHA" ]; then why="$why $(basename $w): not at ${SHA:0:12};"
  elif [ -n "$(git -C $w status --porcelain --untracked-files=no -- models ttnn tt_metal)" ]; then why="$why $(basename $w): edits under models, ttnn or tt_metal;"
  elif [ ! -e $w/ttnn/ttnn/_ttnn.so ] || [ ! -e $w/build_Release/lib/_ttnncpp.so ]; then why="$why $(basename $w): no libraries;"
  else MB=$w; break; fi
done
[ -n "$MB" ] || die "no clean build of main ${SHA:0:12}:$why"
W=$R/tree-main-${SHA:0:12}
[ "$(cat $W/COMMIT 2>/dev/null)" = "$SHA" ] || die "no copy of main's tree at $W (prep1200.sh <ltx-rt commit> <main commit>)"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate || die "no python_env"
export LD_LIBRARY_PATH=$MB/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$MB PYTHONPATH=$W:$MB/ttnn:$MB/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit-main
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*'); do unset "$v"; done
M=/home/smarton/models/sulphur-3/h3-layout; A=/home/smarton/models/lightx2v-h3-turbo
export MINIMAX_H3_MODEL_PATH=$M TT_DIT_CACHE_DIR=$R/dit_cache-main-s3hf
NEED="$W/pytest.ini $W/models/tt_dit/tests/models/minimax_h3 $D/drive_main1200.py $R/frames/ex4-first.png $R/cases.json
  $M/SOURCE.json $M/transformer/diffusion_pytorch_model.safetensors.index.json $M/text_encoder $M/vae $M/audio_vae $M/tokenizer
  $A/minimax_h3_hyperflow_8step_v1.0.safetensors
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
export T1200_FRAME=$R/frames/ex4-first.png T1200_CASES=$R/cases.json T1200_NOISE=3cf73970d8b8d41b T1200_NOISE_AUDIO=2661cf4b2d127018
export T1200_LABEL=$LABEL T1200_SEED=$SEED T1200_LEAF_ONLY=$LEAFONLY
[ "$VAR" = leaf ] || [ -e "$(ls -d $TT_DIT_CACHE_DIR/minimax-h3/transformer*/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json 2>/dev/null | head -1)" ] || die "no own transformer leaf yet: the leaf job comes first"
if [ "${T1200_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_main1200_collect.py
  cp $D/drive_main1200.py $DRV; rc=0
  (cd $R/tmp && T1200_ROOT=$R/tmp/collect-main T1200_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1200) || rc=$?
  rm -f $DRV; exit $rc
fi
if [ "$BUDGET" = check ]; then echo "T1200 main: inputs ok for $LABEL (seed $SEED, leaf only '${LEAFONLY}') at ${SHA:0:12}, build $(basename $MB), kernels $(ls $TT_METAL_CACHE | wc -l) entries, own transformer leaf $(ls -d $TT_DIT_CACHE_DIR/minimax-h3/transformer* 2>/dev/null | grep -c .)"; exit 0; fi
mkdir -p $O || die "cannot write $O"
rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home; cd $OUT || die "no $OUT"
END=$((START + BUDGET))
export HOME=$OUT/home T1200_ROOT=$O T1200_SHA=$SHA T1200_DEADLINE=$((END - 30))
export T1200_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_main1200_job.py
cp $D/drive_main1200.py $DRV || die "cannot copy the driver"
trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "T1200 main: $LABEL from ${SHA:0:12} (build $(basename $MB)), $left s left, job ${T1200_JOB:-none}, $(date '+%F %T %Z')"
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1200 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
ok=0; grep -aqE '(^|[^0-9])1 passed' run.last.log && ! grep -aqE '[0-9]+ (failed|error|skipped)' run.last.log && [ $prc = 0 ] && ok=1
echo "T1200 main: pytest rc $prc ok $ok records $(ls $O/*.json 2>/dev/null | grep -c .) done $([ -e $O/done ] && echo yes || echo no) stopped $(cat $O/stopped 2>/dev/null | cut -c1-160)"
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1200_EXIT=0"; exit 0; fi
# pytest's own timeout cutting the one test is out of time too (the leaf write or the first clip's kernels ran long;
# what a job wrote stays on disk, so the next job goes on from there)
cut=0; grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log && cut=1
if [ $ok = 1 ] || [ $cut = 1 ] || [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then echo "T1200_EXIT=7 (pytest rc $prc, cut by its timeout $cut)"; exit 7; fi
echo "T1200_PYTEST_FAIL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|T1200 main:' run.last.log | head -1 | cut -c1-300)"
[ $prc != 0 ] || prc=6
echo "T1200_EXIT=$prc"; exit $prc
