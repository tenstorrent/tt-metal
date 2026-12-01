#!/bin/bash
# t1104 device job. Usage: run1104.sh <commit> <label> [<budget s>|check]
#   label spike: spike1104.py, one block and one conv over frames of the learned latent upscaler (no model load).
# Tree: the copy of <commit> under the task's data folder (for the spike: plus this task's module file), on task 889's
# build. Ends itself before its limit: 600 s, never more (user msg #945).
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1104; D=$P/t1104
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1104_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1104_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1104_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1104_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }

source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC

case $LABEL in
spike)
  DRIVER=$D/spike1104.py; KEY=test_t1104_spike; O=$R/spike
  for f in $DRIVER $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $TT_METAL_CACHE $R/ref/spike-refs.ok \
    $R/ref/spike-weights.safetensors $R/ref/x_hi.npy $R/ref/rb_hi.npy $R/ref/tc_hi.npy $R/ref/x_lo.npy $R/ref/rb_lo.npy \
    $R/ref/tc_lo.npy $W/models/tt_dit/models/vae/minimax_h3/latent_upscaler_minimax_h3.py; do
    [ -e "$f" ] || { echo "T1104_INPUT missing $f"; exit 3; }
  done ;;
*) echo "T1104_INPUT unknown label $LABEL"; exit 2 ;;
esac
[ "$BUDGET" != check ] || { echo "T1104 check ok: $LABEL on $SHA, build $BUILD"; exit 0; }

left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
export HOME=$O/home T1104_DATA=$R T1104_DEADLINE=$((START + BUDGET - 40)) T1104_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1104_JOB" cache "$TT_METAL_CACHE"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1104_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k $KEY 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  echo "T1104 $LABEL: ok"; exit 0
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1104 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1104_PYTEST_FAIL $LABEL rc=$prc"; exit 6
