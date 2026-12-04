#!/bin/bash
# selftest1306.sh: selftest1306.py in run1306.sh's Python environment (CPU only, no device opened).
set -euo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1275; Q=/home/smarton/fasth3/data/t1306; D=$P/t1306
B=$P/worktrees/t1140-land; W=$R/tree-51a4e808fa4c
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
export T1306_CASES=$R/cases.json T1306_PLAN=cpu-both T1306_LABEL=pin
mkdir -p $Q/tmp; cd $Q/tmp
python "$D/selftest1306.py" "$D/drive_t1306.py"
