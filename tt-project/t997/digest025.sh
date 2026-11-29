#!/bin/bash
# digest025.sh: the safetensors header hash of the Mystic 0.25 test file sulphur stages on blx04 (read-only, seconds),
# with the tree's own safetensors_header_digest. Writes /home/smarton/fasth3/data/t979/k/post/v1tm025.digest once the
# copy is complete (the file is there and no .part file is left); exit 1 while it is not. Changes no default.
# T997_025_FILE and T997_025_OUT move the file and the output (tests).
set -uo pipefail
F=${T997_025_FILE:-/home/sulphur/models/v1/v1tm025.safetensors}; OUT=${T997_025_OUT:-/home/smarton/fasth3/data/t979/k/post/v1tm025.digest}
PART="$(dirname $F)/.$(basename $F).part.*"
W=/home/smarton/fasth3/data/t979/tree-2a13c065d651; B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t889
ls $PART > /dev/null 2>&1 && { echo "copy still running: $(ls -la $PART | awk '{print $5}') bytes"; exit 1; }
[ -s $F ] || { echo "no $F"; exit 1; }
mkdir -p $(dirname $OUT); cd /tmp
h=$(TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 LD_LIBRARY_PATH=$B/build_Release/lib \
  timeout 120 /home/smarton/fasth3/tt-metal/python_env/bin/python -c "
from pathlib import Path
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import safetensors_header_digest as f
print('DIGEST', f(Path('$F')))" 2> /dev/null | awk '$1 == "DIGEST" {print $2}')
[ ${#h} = 64 ] || { echo "no digest read"; exit 2; }
printf '%s  %s  %s bytes  read %s\n' "$h" "$(readlink -f $F)" "$(stat -L -c %s $F)" "$(TZ=America/Los_Angeles date '+%F %H:%M %Z')" > $OUT.tmp && mv $OUT.tmp $OUT
cat $OUT
