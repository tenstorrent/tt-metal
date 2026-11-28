#!/bin/bash
# t979 prep (from #960's prep960.sh), CPU only, safe to rerun: the data folder /home/smarton/fasth3/data/t979 with
#   tree-<sha12>/  a snapshot of <commit>'s Python (git archive; no checkout is moved)
#   dit_cache/     links to the converted weights #828 and #960 use (read only), an own leaf folder for the Mystic file
#   jit/           our own kernel cache, a reflink copy of #960's
#   fixtures/      sulphur's bench cases ex2, ex3, ex6 (sheet, first frame, prompts), copied from its monitor folder
#   prep979.sh <commit>
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t979; S=/home/smarton/fasth3/data/t828; B=$G/tt-project/worktrees/t889
M=/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/comfy_pruned_v1tm_40222982784_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=$R/tree-${HEAD_SHA:0:12}
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/out $R/dit_cache/minimax-h3 $R/fixtures
if [ "$(cat $T/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $T.new; mkdir $T.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $HEAD_SHA > $T.new/COMMIT; mv $T.new $T
fi
E=$R/dit_cache/minimax-h3
for e in $S/dit_cache/minimax-h3/*; do [ -e $E/$(basename $e) ] || [ -L $E/$(basename $e) ] || ln -s $e $E/; done
L=$E/comfy_pruned_v1tm_40222982784_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
if [ ! -e $L/cache_dict.json ]; then
  mkdir -p $L
  for f in $M/*; do [ "$(basename $f)" = cache_dict.json ] || ln -sf $f $L/; done
  cp $M/cache_dict.json $L/cache_dict.json
fi
if [ ! -d $R/jit ]; then rm -rf $R/jit.new; nice -n 19 cp -a --reflink=auto /home/smarton/fasth3/data/t960/jit $R/jit.new; mv $R/jit.new $R/jit; fi
if [ ! -e $R/fixtures/cases.json ]; then
  (cd /home/smarton/sulphur/ltx-server && PYTHONDONTWRITEBYTECODE=1 $G/python_env/bin/python - $R/fixtures <<'PY'
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, "tools")
import ltx_cases
out, cases = Path(sys.argv[1]), []
for seed, ex in ((4243, "ex2"), (4244, "ex3"), (4245, "ex6")):
    case = ltx_cases.load(ex)
    (out / ex).mkdir(exist_ok=True)
    paths = {key: str(shutil.copyfile(case[key], out / ex / Path(case[key]).name)) for key in ("sheet", "first")}
    cases.append(dict(paths, seed=seed, ex=ex, sha=case["sha"], video_prompt=case["video_prompt"], h3_prompt=case["h3_prompt"]))
(out / "cases.json.new").write_text(json.dumps(cases, indent=1))
PY
  )
  mv $R/fixtures/cases.json.new $R/fixtures/cases.json
fi
echo "prep979: tree $T, cache $E, jit $R/jit, fixtures $(ls $R/fixtures | tr '\n' ' ')"
