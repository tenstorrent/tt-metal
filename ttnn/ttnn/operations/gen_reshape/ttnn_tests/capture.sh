#!/bin/bash
# usage: capture.sh <ids file> <tag> : record every ttnn.reshape call form of the tests (generated/gen_reshape_ttnn_tests/<tag>.forms.jsonl)
set -u
IDS=$1; TAG=$2
S=$(cd "$(dirname "$0")/../../../../.." && pwd); HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$S/generated/gen_reshape_ttnn_tests; mkdir -p $OUT
cd $S; source python_env/bin/activate
export TT_METAL_HOME=$S PYTHONPATH=$HERE/capture:$S/ttnn:$S:$S/tools TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="10,9"
export G6_CAPTURE=$OUT/$TAG.forms.jsonl G6_CAPTURE_TRY=${TRY:-1}
rm -f $G6_CAPTURE
.claude/skills/tooling/scripts/chip_run.sh 0 cap_$TAG -t 1200 -- python -c "import sys,pytest; ids=[l.strip() for l in open(sys.argv[1]) if l.strip()]; sys.exit(pytest.main([\"--timeout\",\"120\",\"-q\",\"-p\",\"no:cacheprovider\"]+ids))" $IDS > $OUT/$TAG.cap.out 2>&1
tail -2 $OUT/$TAG.cap.out; wc -l $G6_CAPTURE
