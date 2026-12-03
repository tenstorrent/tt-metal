#!/bin/bash
# prep1180.sh <tag>: the data folder of task #1180's device jobs (CPU only; safe to rerun).
#   tree-<sha12>/  python tree of the ltx-rt head named in COMMIT.<tag> (the built libraries: worktrees/t1140-land)
#   fixtures/      case ex2 (reference sheet and prompt), copied from task #1165's fixtures: the case its job 275 used
# The kernel cache and the converted-weight links are task #1165's, used in place (run1180.sh names them):
#   /home/smarton/fasth3/data/t1165/jit  /home/smarton/fasth3/data/t1165/dit_cache
set -euo pipefail
TAG=${1:?tag}
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal; D=$P/t1180
SHA=$(head -1 $D/COMMIT.$TAG); [ ${#SHA} = 40 ]
T=/home/smarton/fasth3/data/t1180/tree-${SHA:0:12}
mkdir -p /home/smarton/fasth3/data/t1180/tmp /home/smarton/fasth3/data/t1180/out-$TAG /home/smarton/fasth3/data/t1180/fixtures/ex2
if [ ! -e $T ]; then
  N=$(mktemp -d /home/smarton/fasth3/data/t1180/tree-new.XXXXXX)
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $N
  echo $SHA > $N/COMMIT; mv $N $T
fi
cp -n /home/smarton/fasth3/data/t1165/fixtures/ex2/sheet.jpg /home/smarton/fasth3/data/t1180/fixtures/ex2/sheet.jpg
python3 - /home/smarton/fasth3/data/t1165/fixtures/cases.json /home/smarton/fasth3/data/t1180/fixtures <<'PY'
import hashlib, json, sys
case = json.load(open(sys.argv[1]))["ex2"]
case["sheet"] = f"{sys.argv[2]}/ex2/sheet.jpg"
assert hashlib.sha256(open(case["sheet"], "rb").read()).hexdigest() == case["sheet_sha256"]
json.dump({"ex2": case}, open(f"{sys.argv[2]}/cases.json", "w"), indent=1)
PY
echo "prep1180 ok: $T, $(ls /home/smarton/fasth3/data/t1165/jit | tr '\n' ' ')"
