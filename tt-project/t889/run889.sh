#!/bin/bash
# t889 landing e2e job of main's #66705 and the row-max cut on ltx-rt (FastH3 #889; from t857/run857.sh). One blx04 broker job, at most
# 570 s, ends itself, resumes from its out folder. Runs the built landing worktree itself (TT_METAL_HOME), own kernel cache.
#   stage 1 (no clips.done): test_t889_batch.py, one model load: 3 default (dense) clips, 2 Sol (sparse ring op) clips
#   stage 2 (clips.done, no unit.done, 200 s left): the op's CI device tests and both row-max growth tests (ids889.txt), one pytest session
# Both markers -> `complete`. pytest exit 1 (a check failed, not a preempt) -> clips.failed / unit.failed.
# Usage: run889.sh <first 11 chars of the landing head>
set -o pipefail
SNAP=${1:?head}; T0=$(date +%s); END=$((T0 + ${T889_BUDGET:-570}))
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t889; R=/home/smarton/fasth3/data/t889; W=$P/worktrees/t889; OUT=$R/out_$SNAP
say() { echo "[t889] $*"; }
die() { say "$*"; echo "T889_EXIT=2"; exit 2; }
[ ! -e $OUT/complete ] || { say "complete already"; echo "T889_EXIT=0"; exit 0; }
case "$(git -C $W rev-parse HEAD)" in $SNAP*) ;; *) die "worktree head is not $SNAP" ;; esac
# Python, tests and the op's device kernels (compiled from $W when the job runs) need no host rebuild.
git -C $W diff --quiet "$(cat $D/COMMIT.build)" HEAD -- . ':!models/tt_dit' ':!tests' ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || die "the build ($(cat $D/COMMIT.build)) differs from the head in host code"
git -C $W diff --quiet HEAD || die "the worktree has uncommitted changes"
[ -e $W/ttnn/ttnn/_ttnn.so ] && [ -e $W/build_Release/lib/_ttnncpp.so ] || die "no build in $W"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset CI LTX_TRACED H3_SOL_ATTN H3_SOL_TAU MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS MINIMAX_H3_AGMM_MODE \
  MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 \
  MINIMAX_H3_AGMM_PIN_7168_1344 H3_STEPS
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
[ -e $H3_TRANSFORMER_FILE ] && [ -d $MINIMAX_H3_MODEL_PATH/transformer ] || die "model files missing"
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
CASES=/home/smarton/fasth3/data/t769/cases; [ -e $CASES/cases.json ] || die "no $CASES/cases.json"
mkdir -p $OUT/home $R/tmp $TT_METAL_CACHE; cd $OUT || die "no $OUT"
export HOME=$OUT/home T889_OUT=$OUT T889_CASES=$CASES T889_END=$((END - 45))
python -c "import ttnn, models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 as m; assert ttnn.__file__.startswith('$W/') and m.__file__.startswith('$W/'), (ttnn.__file__, m.__file__)" || die "ttnn or the model code is not the landing worktree's"
rc=0
if [ ! -e clips.done ]; then
  DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t889_batch.py
  cp $D/test_t889_batch.py $DRV; trap 'rm -f $DRV' EXIT
  left=$((END - $(date +%s)))
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 15)) "$DRV" -k test_t889_batch 2>&1 | tee -a run.log; rc=${PIPESTATUS[0]}
  rm -f $DRV
  [ $rc != 1 ] || echo "pytest exit 1, job started $T0" > clips.failed
fi
if [ $rc = 0 ] && [ -e clips.done ] && [ ! -e unit.done ]; then
  left=$((END - $(date +%s)))
  if [ $left -ge 200 ]; then
    ids=(); while read -r id; do [ -z "$id" ] || ids+=("$W/tests/nightly/blackhole/sdpa/test_sparse_ring_sdpa.py::$id"); done < $D/ids889.txt
    timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
      --timeout=$((left - 15)) "${ids[@]}" 2>&1 | tee unit.log | grep -aE 'PASSED|FAILED|ERROR|SKIPPED|^=+ ' ; rc=${PIPESTATUS[0]}
    if [ $rc = 0 ] && grep -aqE "^=+ ${#ids[@]} passed" unit.log && ! grep -aqE '^=+ .*(failed|error|skipped)' unit.log; then
      echo ok > unit.done
    else
      [ $rc != 0 ] || rc=7
      [ $rc != 1 ] && [ $rc != 7 ] || echo "pytest exit $rc, job started $T0" > unit.failed
    fi
  else say "no room for the op tests ($left s left): next job"; fi
fi
[ -e clips.done ] && [ -e unit.done ] && echo "$SNAP" > complete
say "job end after $(( $(date +%s) - T0 )) s: clips.done=$([ -e clips.done ] && echo yes || echo no) unit.done=$([ -e unit.done ] && echo yes || echo no)"
echo "T889_EXIT=$rc"; exit $rc
