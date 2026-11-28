#!/bin/bash
# t990 prep (from t979's prep979.sh), CPU only, safe to rerun: the data folder /home/smarton/fasth3/data/t990 with
#   tree-<sha12>/  a snapshot of <commit>'s Python (git archive; no checkout is moved)
#   dit_cache/     links to the converted weights t979's jobs used (read only), own leaf folders for the 10Eros files
#   jit/           our own kernel cache, a reflink copy of t979's
#   fixtures/      sulphur's bench cases ex1..ex6 (sheet, first frame, prompts), copied from its monitor folder;
#                  cases.json lists (case, seed) in render order: ex4 first, seed 42 before 43
#   prep990.sh <commit>
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t990; S=/home/smarton/fasth3/data/t979; B=$G/tt-project/worktrees/t889
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=$R/tree-${HEAD_SHA:0:12}
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/out $R/dit_cache/minimax-h3 $R/fixtures
if [ "$(cat $T/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $T.new; mkdir $T.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $HEAD_SHA > $T.new/COMMIT; mv $T.new $T
fi
E=$R/dit_cache/minimax-h3
for e in $S/dit_cache/minimax-h3/*; do
  n=$(basename $e); [ -e $E/$n ] || [ -L $E/$n ] && continue
  case $n in
    comfy_pruned_v1t*_resident_adaln)  # own leaf: links to the weight files, our own cache_dict.json
      for leaf in $e/*/; do
        L=$E/$n/$(basename $leaf); mkdir -p $L
        for f in $leaf*; do [ "$(basename $f)" = cache_dict.json ] && cp $f $L/ || ln -sf $(readlink -f $f) $L/; done
      done ;;
    *) ln -s $(readlink -f $e) $E/$n ;;
  esac
done
if [ ! -d $R/jit ]; then rm -rf $R/jit.new; nice -n 19 cp -a --reflink=auto $S/jit $R/jit.new; mv $R/jit.new $R/jit; fi
if [ ! -e $R/fixtures/cases.json ]; then
  (cd /home/smarton/sulphur/ltx-server && PYTHONDONTWRITEBYTECODE=1 $G/python_env/bin/python - $R/fixtures <<'PY'
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, "tools")
import ltx_cases
out, loaded = Path(sys.argv[1]), {}
for ex in ("ex4", "ex1", "ex2", "ex3", "ex5", "ex6"):
    case = ltx_cases.load(ex)
    (out / ex).mkdir(exist_ok=True)
    paths = {key: str(shutil.copyfile(case[key], out / ex / Path(case[key]).name)) for key in ("sheet", "first")}
    loaded[ex] = dict(paths, ex=ex, sha=case["sha"], video_prompt=case["video_prompt"], h3_prompt=case["h3_prompt"])
order = [("ex4", 42), ("ex4", 43)] + [(ex, seed) for seed in (42, 43) for ex in loaded if ex != "ex4"]
(out / "cases.json.new").write_text(json.dumps([dict(loaded[ex], seed=seed) for ex, seed in order], indent=1))
PY
  )
  mv $R/fixtures/cases.json.new $R/fixtures/cases.json
fi
echo "prep990: tree $T, cache $E, jit $R/jit, fixtures $(ls $R/fixtures | tr '\n' ' ')"
