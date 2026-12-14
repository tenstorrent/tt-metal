#!/bin/bash
# venv1879.sh: on blx04, build FastH3's CPU scoring environment (the pinned list of blx04's scoring env with CPU torch,
# tt-project/exabox/remote/score-requirements.txt: the commands of harness/bin/fasth3-score-bean-env.sh) at
# /home/smarton/fasth3/data/fasth3-score-venv/venv, against /usr/bin/python3.10, as the copy source for a scoring
# host that may take no outside package (yyz2-d26u08, message id 5096). Task 1879. Run it under fasth3-cpu.
# Prints ENV_OK <hash> or ENV_FAILED; a rerun does nothing when venv/.fh-ok has the list's hash.
set -o pipefail
R=/home/smarton/fasth3/data/fasth3-score-venv
REQ=/home/smarton/fasth3/tt-metal/tt-project/exabox/remote/score-requirements.txt
V=$R/venv
want=$(sha256sum < "$REQ" | cut -c1-16) || { echo "ENV_FAILED no package list"; exit 1; }
if [ "$(cat "$V/.fh-ok" 2> /dev/null)" = "$want" ]; then echo "ENV_OK $want (already built)"; exit 0; fi
mkdir -p "$R/tmp"
export TMPDIR=$R/tmp UV_CONCURRENT_DOWNLOADS=4 UV_CONCURRENT_INSTALLS=4 UV_CONCURRENT_BUILDS=1 UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
rm -rf "$V"
nice -n 19 uv venv --python /usr/bin/python3.10 "$V" &&
  nice -n 19 uv pip install --python "$V/bin/python" --no-deps --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu -r "$REQ" &&
  CUDA_VISIBLE_DEVICES= nice -n 19 "$V/bin/python" -I -c 'import torch, torchvision, decord, clip, pyiqa, vbench; print("torch", torch.__version__)' &&
  echo "$want" > "$V/.fh-ok" && echo "ENV_OK $want" && exit 0
echo ENV_FAILED
exit 1
