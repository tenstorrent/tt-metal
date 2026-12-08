#!/bin/bash
# prep1519.sh: stages task 1519's device jobs under /home/smarton/fasth3/data/t1519. CPU only; run it through
# harness/bin/fasth3-cpu. Run it again at will. It is task 1487's staging (prep1487.sh, prepland1487.sh and
# prepp0c1487.sh in one), for case ex2 (the pan request) instead of ex4:
#  - the tree of the commit in P0C.sha beside this script (ltx-rt e1004b93bcb6, the picture-referenced gain), by
#    git archive;
#  - reflink copies of task 1482's dit_cache and jit; its ex2 start picture and its cases.json (ex4 and ex2);
#  - job/drive_t1519p.py: task 1482's driver at its commit DRV with the name 1482 replaced by 1519, plus task 1487's
#    two edits: arm 2o = arm 2p with MINIMAX_H3_CHROMA_RAMP_TRIM=0, arm po = arm 2p with
#    MINIMAX_H3_CHROMA_PICTURE_REF=0, both keys in REQUEST_KEYS (popped before and after every clip), the log line
#    "chroma ramp trim" kept as chroma_log, label v1tp. The case list (ex4|ex1|ex2) stays.
#  - job/run1519p.sh: task 1482's run script, renamed, both colour keys unset at load, label v1tp on P0C.sha.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); G=/home/smarton/fasth3/tt-metal
S=/home/smarton/fasth3/data/t1482; R=/home/smarton/fasth3/data/t1519; DRV=4091f610860cd876f300f1b131090fed9cc997ec
K=MINIMAX_H3_CHROMA_PICTURE_REF
SHA=$(head -c 40 "$D/P0C.sha"); T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out $R/frames $R/job
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1519 $T is not a tree of $SHA"; exit 3; }
grep -q "^CHROMA_PICTURE_REF_ENV = \"$K\"" $T/models/tt_dit/pipelines/minimax_h3/policy.py ||
  { echo "PREP1519 the tree at $T has no picture gain switch"; exit 3; }
grep -q '^CHROMA_RAMP_TRIM_ENV = "MINIMAX_H3_CHROMA_RAMP_TRIM"' $T/models/tt_dit/pipelines/minimax_h3/policy.py ||
  { echo "PREP1519 the tree at $T has no chroma trim switch"; exit 3; }
for d in dit_cache jit; do
  if [ ! -e $R/$d ]; then rm -rf $R/$d.part; cp -a --reflink=auto $S/$d $R/$d.part; mv $R/$d.part $R/$d; fi
done
find $R/dit_cache -name '*.lock' -delete
[ -z "$(find $R/dit_cache $R/jit -xtype l -print -quit)" ] || { echo "PREP1519 broken link under dit_cache or jit"; exit 3; }
for f in ex2-first.png ex4-first.png ex4-last.png; do  # the ex4 two: run1519p.sh checks them as inputs; no clip here uses them
  cp -n $S/frames/$f $R/frames/$f; done
cmp -s $S/cases.json $R/cases.json || cp $S/cases.json $R/cases.json
cp $D/P0C.sha $R/job/P0C.sha
git -C $G show $DRV:tt-project/t1482/drive_t1482.py | sed -e 's/1482/1519/g' > $R/tmp/drive_t1519.orig.py
python3 -I - $R/tmp/drive_t1519.orig.py $R/job/drive_t1519p.py.new <<'PY'
import sys

src = open(sys.argv[1]).read()
K, T = "MINIMAX_H3_CHROMA_PICTURE_REF", "MINIMAX_H3_CHROMA_RAMP_TRIM"
assert '"po"' not in src and '"2o"' not in src
edits = [  # (old, new): each old text is in the driver exactly once; first task 1487's prepland edits, then prepp0c's
    ('    "2p": "lcm",\n', '    "2p": "lcm",\n    "2o": "lcm",  # t1487: arm 2p with %s=0 (TRIM_OF)\n' % T),
    ('TWO = (\n    "2i",\n    "2p",\n', 'TWO = (\n    "2i",\n    "2p",\n    "2o",\n'),
    ('arm in ("2x", "2p", "2i")', 'arm in ("2x", "2p", "2o", "2i")'),
    ('    "MINIMAX_H3_PROMPT_KEYFRAMES",\n)\n', '    "MINIMAX_H3_PROMPT_KEYFRAMES",\n    "%s",\n)\n' % T),
    ('STEPS_OF = {"2t": 12}', 'TRIM_OF = {"2o": "0"}  # %s: the chroma trim off (unset: the tree decides)\n'
     'STEPS_OF = {"2t": 12}' % T),
    ('            env["MINIMAX_H3_REFINE_COLOR"] = COLOR_OF[c["arm"]]\n',
     '            env["MINIMAX_H3_REFINE_COLOR"] = COLOR_OF[c["arm"]]\n'
     '        if c["arm"] in TRIM_OF:\n            env["%s"] = TRIM_OF[c["arm"]]\n' % T),
    ('"one pass")  # fmt: skip', '"one pass", "chroma ramp trim")  # fmt: skip'),
    ('            "sampler_log": [x for x in lines if "sampler" in x][:4],\n',
     '            "sampler_log": [x for x in lines if "sampler" in x][:4],\n'
     '            "chroma_log": [x for x in lines if "chroma ramp trim" in x][:4],\n'),
    ('asked is None and LABEL == "v1tl"', 'asked is None and LABEL == "v1tl" and hasattr(policy, "REFINE_COLOR_ENV")'),
    ('    "2o": "lcm",', '    "po": "lcm",  # t1487: arm 2p with %s=0\n    "2o": "lcm",' % K),
    ('    "2p",\n    "2o",\n', '    "2p",\n    "2o",\n    "po",\n'),
    ('arm in ("2x", "2p", "2o", "2i")', 'arm in ("2x", "2p", "2o", "po", "2i")'),
    ('    "%s",\n)\n' % T, '    "%s",\n    "%s",\n)\n' % (T, K)),
    ('            env["%s"] = TRIM_OF[c["arm"]]\n' % T,
     '            env["%s"] = TRIM_OF[c["arm"]]\n        if c["arm"] == "po":\n            env["%s"] = "0"\n' % (T, K)),
    ('    "v1tl": "v1t",\n', '    "v1tl": "v1t",\n    "v1tp": "v1t",\n'),
]
for old, new in edits:
    assert src.count(old) == 1, f"{src.count(old)} of {old!r}"
    src = src.replace(old, new)
assert src.startswith("# READY1519\n")
assert "(ex4|ex1|ex2)(s|fl)" in src
compile(src, "drive_t1519p.py", "exec")
open(sys.argv[2], "w").write(src)
PY
mv $R/job/drive_t1519p.py.new $R/job/drive_t1519p.py
git -C $G show $DRV:tt-project/t1482/run1482.sh | sed -e 's/1482/1519/g' \
  -e "s/MINIMAX_H3_REFINE_COLOR CI SLURM_JOB_ID/MINIMAX_H3_REFINE_COLOR MINIMAX_H3_CHROMA_RAMP_TRIM $K CI SLURM_JOB_ID/" \
  -e 's/drive_t1519\.py/drive_t1519p.py/' -e 's/v1th | v1tl |/v1th | v1tl | v1tp |/' \
  -e '/^\[ "\$LABEL" != v1tl \]/a [ "$LABEL" != v1tp ] || SHA=$(head -c 40 "$D/P0C.sha")  # label v1tp: the second commit (the picture gain)' \
  > $R/job/run1519p.sh.new
grep -q "MINIMAX_H3_CHROMA_RAMP_TRIM $K CI SLURM_JOB_ID" $R/job/run1519p.sh.new && grep -q '^\[ "\$LABEL" != v1tp \]' $R/job/run1519p.sh.new &&
  grep -q 'v1tl | v1tp |.*drive_t1519p.py' $R/job/run1519p.sh.new || { echo "PREP1519 run1519p.sh did not take its edits"; exit 3; }
mv $R/job/run1519p.sh.new $R/job/run1519p.sh
echo "PREP1519 ok: tree $(cat $T/COMMIT); $(ls $R | tr '\n' ' '); job $(ls $R/job | tr '\n' ' '); frames $(ls $R/frames | tr '\n' ' ')"
