#!/bin/bash
# t914: rebuild the shared VBench environment at its old path. Task 975's disk clean-up (run 3465) deleted
# /home/smarton/fasth3/data/t707/vbench_env at 07:08 PST 11-28, so every fasth3-score start failed.
# Packages: the pinned list saved on 11-27 for exabox (tt-project/exabox/remote/score-requirements.txt), turned
# back into blx04's form (PyPI torch instead of its +cpu build, opencv-python beside the headless build that
# tt-project/t707/vbenv707.sh installed). The weights (vbench_cache) were not deleted.
set -eo pipefail
ROOT=/home/smarton/fasth3/tt-metal; V=/home/smarton/fasth3/data/t707/vbench_env
REQ=$ROOT/tt-project/exabox/remote/score-requirements.txt
[ -e $V/bin/python.fasth3-score ] && { echo "[vbenv] $V is already there"; exit 0; }
T=$(mktemp -d)
grep -v '^#' $REQ | sed -E 's/^(torch|torchvision)==([0-9.]+)\+cpu$/\1==\2/; s/^opencv-python-headless==/opencv-python==/' > $T/req.txt
[ -x $V/bin/python ] || uv venv --python 3.10 $V
uv pip install --python $V/bin/python -r $T/req.txt "opencv-python-headless<4.11"
$V/bin/python -c "import vbench, torch, decord, numpy, cv2; print('vbench ok', torch.__version__, numpy.__version__, cv2.__version__)"
$ROOT/tt-project/harness/bin/fasth3-score --install-guard
uv pip freeze --python $V/bin/python.fasth3-score | grep -vE '^(nvidia-|cuda-|triton==|opencv-python-headless==)' |
  sed -E 's/^(torch|torchvision)==([0-9.]+)$/\1==\2+cpu/; s/^opencv-python==/opencv-python-headless==/' > $T/now.txt
if diff <(grep -v '^#' $REQ) $T/now.txt > $T/diff.txt; then echo "[vbenv] package list equals the 11-27 list"; else echo "[vbenv] package list differs from the 11-27 list:"; cat $T/diff.txt; fi
echo "[vbenv] done $(TZ=America/Los_Angeles date '+%H:%M PST')"
