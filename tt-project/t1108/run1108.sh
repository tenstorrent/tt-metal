#!/bin/bash
# t1108 blx04 broker job: one arm of the repainted-background row from the tt-metal main build (worktrees/t1108-main),
# one model load, the start-frame clips of case ex4 for seeds 42, 43, 44 that are not on disk yet.
#   run1108.sh <commit> <m025|v1t|hf|lx> [budget seconds, default 570 | check]
# No file of main's is edited: the driver is copied in as an extra test file and removed again. Nothing large is
# written: the converted leaves of #1060 are read through links, a transformer with no leaf is converted in memory.
# Ends by itself before the 600 s job limit. Exit 0 = all three clips there; 7 = out of time, the next job goes on;
# 3 = an input is missing; else the pytest code.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1108; D=$(cd "$(dirname "$0")" && pwd)
W=$P/worktrees/t1108-main; C60=/home/smarton/fasth3/data/t1060/dit_cache/minimax-h3
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; START=$(date +%s)
die() { echo "t1108: $*"; echo "T1108_EXIT=3"; exit 3; }
case $LABEL in m025|v1t|hf|lx) ;; *) die "unknown label $LABEL" ;; esac
[ "$(cat $D/build1108.done 2>/dev/null)" = 0 ] || die "the build of $W is not done clean"
[ "$(cat $D/COMMIT.build 2>/dev/null)" = "$SHA" ] || die "the build is of $(cat $D/COMMIT.build 2>/dev/null), not $SHA"
[ "$(git -C $W rev-parse HEAD)" = "$SHA" ] || die "$W is not at $SHA"
[ -z "$(git -C $W status --porcelain --untracked-files=no -- models ttnn tt_metal)" ] || die "$W has edits under models, ttnn or tt_metal"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate || die "no python_env"
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*'); do unset "$v"; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$R/dit_cache
M=/home/smarton/models/minimax-h3; A=/home/smarton/models/lightx2v-h3-turbo; I=/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4
NEED="$W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $D/drive_t1108.py $D/repack1108.py $I/first.jpg $I/prompt.txt
  $M/transformer/diffusion_pytorch_model.safetensors.index.json $M/text_encoder $M/vae $M/audio_vae $M/tokenizer
  $C60/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP/cache_dict.json"
case $LABEL in
  m025) NEED="$NEED /home/sulphur/models/v1/v1tm025.safetensors" ;;
  v1t) NEED="$NEED /home/sulphur/models/v1/v1t.safetensors" ;;
  hf) NEED="$NEED $A/minimax_h3_hyperflow_8step_v1.0.safetensors" ;;
  lx) NEED="$NEED $A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors" ;;
esac
for f in $NEED; do [ -e "$f" ] || die "missing $f"; done
mkdir -p $R/tmp $R/jit $R/out $R/dit_cache/minimax-h3 || die "cannot write under $R"
# #1060's converted leaves (same pipeline code: one changed line since its commit), read through links
for leaf in $C60/*; do
  [ -d "$leaf" ] || continue
  [ -e "$R/dit_cache/minimax-h3/$(basename $leaf)" ] || ln -s "$leaf" "$R/dit_cache/minimax-h3/$(basename $leaf)" || die "cannot link $leaf"
done
O=$R/out/${SHA:0:12}-$LABEL
if [ "$BUDGET" = check ]; then echo "t1108: inputs ok for $LABEL at ${SHA:0:12}"; exit 0; fi
mkdir -p $O || die "cannot write $O"
rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home; cd $OUT || die "no $OUT"
END=$((START + BUDGET))
export HOME=$OUT/home T1108_DIR=$D T1108_ROOT=$O T1108_LABEL=$LABEL T1108_SHA=$SHA T1108_DEADLINE=$((END - 30))
export T1108_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1108_job.py
cp $D/drive_t1108.py $DRV || die "cannot copy the driver"
trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "t1108: $LABEL from ${SHA:0:12}, $left s left, job ${T1108_JOB:-none}, $(date '+%F %T %Z')"
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1108 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
ok=0; grep -aqE '(^|[^0-9])1 passed' run.last.log && ! grep -aqE '[0-9]+ (failed|error|skipped)' run.last.log && [ $prc = 0 ] && ok=1
echo "t1108: pytest rc $prc ok $ok clips $(ls $O/*.mp4 2>/dev/null | grep -vc tmp) done $([ -e $O/done ] && echo yes || echo no) stopped $(cat $O/stopped 2>/dev/null | cut -c1-120)"
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1108_EXIT=0"; exit 0; fi
# pytest's own timeout cutting the one test is out of time too (job 007: cut in the first clip's audio decode while its
# kernels compiled; what a job compiles stays in the JIT cache, so the next job goes on from there)
cut=0; grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log && cut=1
if [ $ok = 1 ] || [ $cut = 1 ] || [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then echo "T1108_EXIT=7 (pytest rc $prc, cut by its timeout $cut)"; exit 7; fi
echo "T1108_PYTEST_FAIL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|t1108:' run.last.log | head -1 | cut -c1-300)"
[ $prc != 0 ] || prc=6
echo "T1108_EXIT=$prc"; exit $prc
