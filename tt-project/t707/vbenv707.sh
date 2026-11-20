#!/bin/bash
# t707: the VBench venv (CPU only), apart from python_env, built as models/tt_dit/models/MiniMaxH3.md documents.
# Its weights go to data/t707/vbench_cache (seeded from ~/.cache/vbench), torch hub files to its torch_hub folder.
set -eo pipefail
R=/home/smarton/fasth3/data/t707; V=$R/vbench_env; C=$R/vbench_cache
[ -x $V/bin/python ] || uv venv --python 3.10 $V
uv pip install --python $V/bin/python vbench decord "numpy==1.26.4" "opencv-python-headless<4.11" "setuptools<81"
mkdir -p $C/torch_hub
cp -rn ~/.cache/vbench/. $C/
$V/bin/python -c "import vbench, torch, decord, numpy; print('vbench ok', torch.__version__, numpy.__version__)"
