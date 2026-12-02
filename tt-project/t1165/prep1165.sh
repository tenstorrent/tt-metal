#!/bin/bash
# prep1165.sh: the data folder of task #1165's device job (CPU only; safe to rerun).
#   tree-<sha12>/  python tree of the ltx-rt head named in COMMIT.run (the built libraries: worktrees/t1140-land)
#   jit/           kernel cache: reflink copies of #1125's (tip build, v1t with the four off), #1143's and #1115's (ref2va)
#   dit_cache/     a folder of our own with #1125's links to the converted weights: a leaf the tree converts lands here
#   fixtures/      case ex2 of #1115 (reference sheet and prompt)
set -euo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1165; D=$P/t1165
Q=/home/smarton/fasth3/data
SHA=$(head -1 $D/COMMIT.run); T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out $R/fixtures/ex2
if [ ! -e $T ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
if [ ! -e $R/jit ]; then
  rm -rf $R/jit.new
  nice -n 19 cp -a --reflink=auto $Q/t1125/jit $R/jit.new
  nice -n 19 cp -an --reflink=auto $Q/t1143/jit-tip/. $R/jit.new/
  nice -n 19 cp -an --reflink=auto $Q/t1115/jit/. $R/jit.new/
  mv $R/jit.new $R/jit
fi
if [ ! -e $R/dit_cache ]; then
  rm -rf $R/dit_cache.new
  cp -a --reflink=auto $Q/t1125/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete
  mv $R/dit_cache.new $R/dit_cache
fi
cp -n $Q/t1115/fixtures/ex2/sheet.jpg $R/fixtures/ex2/sheet.jpg
python3 - $Q/t1115/fixtures/cases.json $R/fixtures <<'PY'
import hashlib, json, sys
case = json.load(open(sys.argv[1]))["ex2"]
case["sheet"] = f"{sys.argv[2]}/ex2/sheet.jpg"
assert hashlib.sha256(open(case["sheet"], "rb").read()).hexdigest() == case["sheet_sha256"]
json.dump({"ex2": case}, open(f"{sys.argv[2]}/cases.json", "w"), indent=1)
PY
echo "prep1165 ok: $T, $(ls $R/jit | tr '\n' ' ')"
