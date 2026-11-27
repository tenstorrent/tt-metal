#!/bin/bash
# fh-score-env.sh (exabox login node): builds FastH3's VBench scoring environment, /data/smarton/fasth3/vbench_env,
# from bin/score-requirements.txt: blx04's package list without the CUDA libraries, with the CPU build of the same
# torch. Its python is the uv python of the device env ($F/uv-python, on /data: every node sees it). A rerun does
# nothing while the list is unchanged ($V/.fh-ok holds its hash). Started by tt-project/exabox/score-stage.sh env;
# log $F/score/env.log, last line "ENV_OK <hash>" or "ENV_FAILED". Used by fasth3-score --exabox (user msg 1108).
set -u
F=/data/smarton/fasth3; V=$F/vbench_env; R=$F/bin/score-requirements.txt
want=$(sha256sum < $R | cut -c1-16)
[ "$(cat $V/.fh-ok 2>/dev/null)" != "$want" ] || { echo "ENV_OK $want (already built)"; exit 0; }
mkdir -p $F/score; exec 9> $F/score/.env.lock; flock -n 9 || { echo "another build is running"; exit 1; }
export UV_CACHE_DIR=$F/uv-cache UV_PYTHON_INSTALL_DIR=$F/uv-python
PY=$(ls $F/uv-python/cpython-3.10.*-linux-x86_64-gnu/bin/python3.10 | tail -1)
rm -rf $V
nice -n 19 uv venv --python "$PY" $V &&
  nice -n 19 uv pip install --python $V/bin/python --no-deps --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu -r $R &&
  CUDA_VISIBLE_DEVICES= $V/bin/python -c 'import torch, torchvision, decord, clip, pyiqa, vbench; print("torch", torch.__version__)' &&
  echo $want > $V/.fh-ok && { echo "ENV_OK $want"; exit 0; }
echo "ENV_FAILED"; exit 1
