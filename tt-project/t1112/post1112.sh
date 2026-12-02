#!/bin/bash
# post1112.sh <label>...   the export (crf 17) and the strip of every clip the label's job kept; no measure.
# Host CPU only, through fasth3-cpu (cores 16-23, one process of this task at a time); python -I, run from the
# data folder's tmp, not from the clips' or the scripts' folder.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1112
export TTP_TASK_ID=${TTP_TASK_ID:-1112}
mkdir -p $R/tmp; cd $R/tmp
exec $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/post1112.py "$@"
