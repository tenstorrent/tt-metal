#!/bin/bash
# t1071 prep (from t1070's prep1070.sh), CPU only, safe to rerun: the data folder /home/smarton/fasth3/data/t1071 with
#   tree-<sha12>/  a snapshot of <commit>'s Python (git archive; no checkout is moved)
#   dit_cache/     a copy of task 1070's folder of links to the converted weights (links copy as links)
#   fixture/       task 1070's start + last frame case (cam1_s0), copied, and its case.json
#   prep1071.sh <commit>
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1071; B=$G/tt-project/worktrees/t889
S=/home/smarton/fasth3/data/t1070/dit_cache; F=/home/smarton/fasth3/data/t1070/fixture
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=$R/tree-${HEAD_SHA:0:12}
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/out $R/fixture
if [ "$(cat $T/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $T.new; mkdir $T.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $HEAD_SHA > $T.new/COMMIT; mv $T.new $T
fi
if [ ! -d $R/dit_cache ]; then rm -rf $R/dit_cache.new; cp -a "$(readlink -f $S)" $R/dit_cache.new; mv $R/dit_cache.new $R/dit_cache; fi
if [ ! -e $R/fixture/case.json ]; then
  $G/python_env/bin/python - $F/case.json $R/fixture <<'PY'
import json, shutil, sys
from pathlib import Path
case, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
for key in ("first", "last"):
    case[key] = str(shutil.copyfile(case[key], out / Path(case[key]).name))
(out / "case.json.new").write_text(json.dumps(case, indent=1) + "\n")
PY
  mv $R/fixture/case.json.new $R/fixture/case.json
fi
echo "prep1071: tree $T, cache $R/dit_cache, fixture $(ls $R/fixture | tr '\n' ' ')"
