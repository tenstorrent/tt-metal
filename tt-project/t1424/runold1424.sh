#!/bin/bash
# runold1424.sh <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1424 (order o569, message id 3556): old Eros (file q7a) start-picture clips of case
# ex4 at 1344x768 on an EARLIER ltx-rt python tree, the same request, seeds and start noise as arm S (run1424.sh).
# Only models/ and tests/ are from the earlier date (a `git archive` copy under /home/smarton/fasth3/data/t1424): they
# run on today's ttnn build (task #1140's, as arm S) and read today's converted weights from a reflink copy of
# today's cache (dit_cache_1115), so the earlier tree writes nothing into the caches other jobs use. The
# transformer's weights load as a cache hit or the job fails (drive_old1424.py).
# Labels: T1115 = ltx-rt 6796f8d2b3e8, the last first-parent commit of 11-15 (19:55 PST).
#   B11 = the same python tree on the oldest whole ttnn build still kept on blx04 (task #764's, of 11-26 PST).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
case $LABEL in
  T1115) SHA=6796f8d2b3e84f3a32e8d7f91db65ad39496d0b3 ;;
  B11) SHA=6796f8d2b3e84f3a32e8d7f91db65ad39496d0b3 ;;  # the same python tree on the ttnn build kept from 11-26
  *) echo "T1424_INPUT unknown label $LABEL"; exit 2 ;;
esac
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1424; D=$P/t1424
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1424_INPUT task 1140's build is not finished clean"; exit 3; }
# B11: this task's reflink copy (b11/tree, no .git) of kept worktree t764, ltx-rt of 11-26 18:46 PST plus 4 commits
# (head dd353bb06b04), built 11-26 20:18 PST, with a kernel cache of its own; worktree t764 itself is only read.
[ $LABEL != B11 ] || { B=$R/b11/tree; BUILD=$(cat $R/b11/COMMIT.build 2>/dev/null); JIT=$R/jit-b11; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1424_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1424_INPUT no tree copy of $SHA at $W"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
for k in $(env | grep -oE '^(H3|MINIMAX_H3|TT_DIT|LTX)_[A-Z0-9_]+'); do unset $k; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache_1115
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$R/q7a.safetensors
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAF=$E/comfy_pruned_q7a_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$R/out/$LABEL
export T1424_ROOT=$O T1424_LABEL=$LABEL T1424_CASES=$R/cases.json T1424_FRAMES=$R/frames T1424_PLAN=$PLAN T1424_OPT=$OPT \
  T1424_WANT=$D/want-S.json
for f in $H3_TRANSFORMER_FILE $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $T1424_CASES $R/frames/ex4-first.png $TT_METAL_CACHE $T1424_WANT $D/drive_old1424.py; do
  [ -e "$f" ] || { echo "T1424_INPUT missing $f"; exit 3; }
done
SW="$(env | grep -E '^(H3|MINIMAX_H3|TT_DIT|LTX)_' | sort | tr '\n' ' ')"
[ "$BUDGET" != check ] || { echo "T1424 check ok: $LABEL on $SHA (python tree), build $BUILD, plan $PLAN, optional ${OPT:-none}, switches $SW"; exit 0; }
DRIVER=$D/drive_old1424.py
if [ "${T1424_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1424_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1424_ROOT=$R/tmp/collect T1424_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1424) || rc=$?
  rm -f $DRV; exit $rc
fi
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1424_COMMIT=$want
export HOME=$O/home T1424_DEADLINE=$((START + BUDGET - 40)) T1424_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1424_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" switches "$SW"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1424_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1424 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1424 $LABEL: ok"; exit 0; fi
  echo "T1424 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1424 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1424 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1424_PYTEST_FAIL $LABEL rc=$prc"; exit 6
