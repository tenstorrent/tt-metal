#!/bin/bash
# rungd1151.sh <guard commit> gd <budget s, at most 570>|check <plan> [-]
# The sixth blx04 broker job of task #1151: only the device test
# test_vae_minimax_h3.py::test_fl2va_conditioning_rows_proxy on the tree of the guard commit, float32 first and then
# bfloat16, each its own pytest process on one device. It logs the least-squares gain of the device rows on the CPU
# rows (kept in out/gd/guard.kept). Job 236 could not import the test's reference: python_env's diffusers 0.38.0 has no
# autoencoder_kl_minimax_h3, so $R/refshim (a link to the diffusers 0.40.0 of task 1124's reference venv, that package
# only) goes first on PYTHONPATH here. No clip is rendered and nothing is timed.
# Libraries: task 1140's post-merge build (worktree t1140-land); kernel cache: our own.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1151
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build)
[ "$LABEL" = gd ] && [ "$PLAN" = guard ] || { echo "T1151_INPUT only label gd with plan guard"; exit 2; }
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1151_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1151_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1151_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1151_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1151_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$R/refshim:$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC H3_VAE_ENCODER_BF16 MINIMAX_H3_DRAM_PROBE
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
O=$R/out/$LABEL
GUARD=$W/models/tt_dit/tests/models/minimax_h3/test_vae_minimax_h3.py
for f in $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/vae $TT_METAL_CACHE $GUARD \
  $R/refshim/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py; do
  [ -e "$f" ] || { echo "T1151_INPUT missing $f"; exit 3; }
done
[ "$(ls $R/refshim)" = diffusers ] || { echo "T1151_INPUT $R/refshim holds more than diffusers"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1151 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN"; exit 0; }
mkdir -p $O/home $R/tmp; cd $O || exit 3
export HOME=$O/home T1151_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" job "$T1151_JOB" plan "$PLAN"
ended=0
for dt in fp32 bf16; do
  [ ! -e $O/guard.$dt.done ] || { ended=$((ended + 1)); continue; }
  left=$((START + BUDGET - $(date +%s)))
  [ $dt = fp32 ] && lim=285 || lim=$((left - 10))
  [ $lim -ge 60 ] || { echo "T1151 guard $dt: $left s left, not started"; continue; }
  timeout --foreground -k 10 $lim python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((lim - 15)) \
    "$GUARD" -k "test_fl2va_conditioning_rows_proxy and $dt" 2>&1 | tee guard.last.log | tee -a guard.log
  grc=${PIPESTATUS[0]}
  grep -aE 'fl2va conditioning rows gain|float32 encoder gain|PCC|(PASSED|FAILED|ERROR|SKIPPED)|^E  |^=+ .*(passed|failed|error|skipped)' guard.last.log |
    cut -c1-300 | sed "s/^/job $T1151_JOB $dt: /" | tee -a guard.kept
  if [ $grc = 124 ] || [ $grc = 130 ] || [ $grc = 143 ] || grep -aqE 'from pytest-timeout' guard.last.log; then
    echo "T1151 guard $dt: cut (rc $grc)"
  else
    echo "$grc" > $O/guard.$dt.done; ended=$((ended + 1)); echo "T1151 guard $dt: pytest rc $grc"
  fi
done
[ $ended = 2 ] || { echo "T1151 $LABEL: $ended of 2 dtypes ran to an end: resumable"; exit 7; }
echo "T1151 $LABEL: ok (fp32: $(cat $O/guard.fp32.done), bf16: $(cat $O/guard.bf16.done))"; exit 0
