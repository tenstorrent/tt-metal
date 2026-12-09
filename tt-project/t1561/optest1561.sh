#!/bin/bash
# optest1561.sh <commit> <budget s, at most 570>|check: one blx04 job, the op test of the extra SDPA worker cores
# (models/tt_dit/tests/unit/test_ring_joint_attention.py::test_ring_joint_sdpa_extra_cores) on the head's tree copy
# and its keyed build, as run1561.sh sets them up. Exit 0 passed, 7 stopped by the clock (the next job resumes on a
# warm kernel cache), 6 failed, 2/3 bad input.
set -o pipefail
START=$(date +%s); SHA=$1; BUDGET=$2
[ -n "$SHA" ] && [ -n "$BUDGET" ] || { echo "OPTEST_INPUT usage: optest1561.sh <commit> <budget>|check"; exit 2; }
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "OPTEST_INPUT budget $BUDGET over 570"; exit 2; }
Q=/home/smarton/fasth3/data/t1561; W=$Q/tree-${SHA:0:12}
B=$(cat $W/BUILD 2>/dev/null); want=$(cat $W/COMMIT 2>/dev/null)
[ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "OPTEST_INPUT no tree copy of $SHA at $W"; exit 3; }
[ -n "$B" ] && [ -e $B/.fh-build-ok ] || { echo "OPTEST_INPUT no finished build at $B"; exit 3; }
[ -e $Q/jit.copied ] || { echo "OPTEST_INPUT no kernel cache copy at $Q/jit"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp TT_METAL_CACHE=$Q/jit
TEST=$W/models/tt_dit/tests/unit/test_ring_joint_attention.py::test_ring_joint_sdpa_extra_cores
O=$Q/out/optest; mkdir -p $O/home $Q/tmp; cd $O || exit 3
if [ "$BUDGET" = check ]; then
  # No pytest collect here: the test file asks the cluster for its type at import, which needs a device.
  python - ${TEST%%::*} > check.log 2>&1 <<'PY' || { echo "OPTEST_INPUT check failed: $(tail -1 check.log)"; exit 3; }
import ast, os, sys
import ttnn
assert ttnn.__file__.startswith(os.environ["TT_METAL_HOME"] + "/"), ttnn.__file__
names = [n.name for n in ast.parse(open(sys.argv[1]).read()).body if isinstance(n, ast.FunctionDef)]
assert "test_ring_joint_sdpa_extra_cores" in names, "the op test is not in the tree copy"
PY
  echo "OPTEST check ok: $SHA, build $B"; exit 0
fi
export HOME=$O/home
left=$((START + BUDGET - $(date +%s)))
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$TEST" 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  echo "OPTEST ok"; exit 0
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "OPTEST stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "OPTEST_FAIL rc=$prc"; exit 6
