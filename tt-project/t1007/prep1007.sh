#!/bin/bash
# t1007 prep (from #979's prep979.sh), CPU only, safe to rerun: the data folder /home/smarton/fasth3/data/t1007 with
#   tree-<sha12>/  a snapshot of <commit>'s Python (git archive; no checkout is moved)
#   dit_cache/     links to the converted weights #828 and #979 use (read only), an own leaf folder for the Mystic file
#   jit/           our own kernel cache, a reflink copy of #979's (which holds #960's 15 s kernels)
#   fixtures/      cases.json: #990's camera-motion cases cam1/cam2 (seeds 0, 1, 2; static background), each with its
#                  first frame as the one reference picture and a reference prompt in sulphur's format
#   prep1007.sh <commit>
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1007; S=/home/smarton/fasth3/data/t828; B=$G/tt-project/worktrees/t889
C=/home/smarton/fasth3/data/t979/fixtures-cam
M=/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/comfy_pruned_v1tm_40222982784_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=$R/tree-${HEAD_SHA:0:12}
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/dit_cache/minimax-h3 $R/fixtures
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
if [ ! -d $R/jit ]; then rm -rf $R/jit.new; nice -n 19 cp -a --reflink=auto /home/smarton/fasth3/data/t979/jit $R/jit.new; mv $R/jit.new $R/jit; fi
if [ ! -e $R/fixtures/cases.json ]; then
  $G/python_env/bin/python - $C/cases.json $R/fixtures <<'PY'
import json, shutil, sys
from pathlib import Path
src, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
SHEET = {
    "cam1": "A photograph of a quiet old-town street at midday: stone facades, painted shop signs with clear lettering, "
            "a red postbox, wrought-iron balconies and parked bicycles. A young woman in a yellow raincoat stands by a "
            "doorway, reading a paper map.",
    "cam2": "A photograph of a street market in bright overcast daylight: a woman in a green coat walks past a row of "
            "market stalls in front of a brick wall, with wooden crates of fruit, hand-written price signs and striped "
            "awnings.",
}
HEAD = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
cases = []
for case in src:
    folder = out / f"{case['ex']}_s{case['seed']}"
    folder.mkdir(exist_ok=True)
    paths = {key: str(shutil.copyfile(case[key], folder / Path(case[key]).name)) for key in ("first", "last")}
    cases.append(dict(ex=case["ex"], seed=case["seed"], video_prompt=case["video_prompt"], sheet=paths["first"], **paths,
                      h3_prompt=f"{HEAD} Reference sheet: {SHEET[case['ex']]} Generated video: {case['video_prompt']}"))
(out / "cases.json.new").write_text(json.dumps(cases, indent=1))
PY
  mv $R/fixtures/cases.json.new $R/fixtures/cases.json
fi
echo "prep1007: tree $T, cache $E, jit $R/jit, fixtures $(ls $R/fixtures | tr '\n' ' ')"
