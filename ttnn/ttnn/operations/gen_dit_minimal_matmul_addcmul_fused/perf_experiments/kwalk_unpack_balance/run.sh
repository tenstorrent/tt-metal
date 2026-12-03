#!/bin/bash
# Usage: run.sh <tag> "<cell,cell,...>"   -- one device session over the cells (one fresh launch each).
TT=$(cd "$(dirname "$0")"/../../../../../.. && pwd)
D=$(cd "$(dirname "$0")" && pwd)
mkdir -p $D/logs
cd $TT
source python_env/bin/activate
KWB_CELLS="$2" scripts/run_safe_pytest.sh --run-all $D/test_kwb.py --rootdir="$D" --confcutdir="$TT" > $D/logs/$1.txt 2>&1
echo "exit=$?"
grep -aE "^KWB |SAFE_PYTEST_RESULT|^FAILED|^ERROR|AssertionError|error:|hang" $D/logs/$1.txt | grep -v "^ccache" | head -40
