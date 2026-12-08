#!/bin/bash
# prepp0c1487.sh: stages the device on/off job of task 1487's second commit (form p0c: the gain of the start picture
# over decoded frame 0), after prepland1487.sh; CPU only, run it through harness/bin/fasth3-cpu. Run it again at will.
#  - the tree of the commit in P0C.sha beside this script, by git archive as prepland1487.sh makes the head's tree;
#    job/P0C.sha. Label v1tp renders on it.
#  - job/drive_t1487p.py: job/drive_t1487.py plus label v1tp and
#      arm po = arm 2p with MINIMAX_H3_CHROMA_PICTURE_REF=0 in the clip's request env (ARMS, TWO, the 5 s list), the
#      key in REQUEST_KEYS (popped before and after every clip, so no other arm ever has it set).
#  - job/run1487p.sh: job/run1487.sh with label v1tp on the commit of P0C.sha, the driver above, and
#    MINIMAX_H3_CHROMA_PICTURE_REF unset at load.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1487
K=MINIMAX_H3_CHROMA_PICTURE_REF; SHA=$(head -c 40 "$D/P0C.sha"); T=$R/tree-${SHA:0:12}
[ -s $R/job/drive_t1487.py ] && [ -s $R/job/run1487.sh ] || { echo "PREPP0C1487 run prepland1487.sh first"; exit 3; }
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREPP0C1487 $T is not a tree of $SHA"; exit 3; }
grep -q "^CHROMA_PICTURE_REF_ENV = \"$K\"" $T/models/tt_dit/pipelines/minimax_h3/policy.py ||
  { echo "PREPP0C1487 the tree at $T has no picture gain switch"; exit 3; }
cp $D/P0C.sha $R/job/P0C.sha
python3 -I - $R/job/drive_t1487.py $R/job/drive_t1487p.py.new <<'PY'
import sys

src = open(sys.argv[1]).read()
K, T = "MINIMAX_H3_CHROMA_PICTURE_REF", "MINIMAX_H3_CHROMA_RAMP_TRIM"
assert '"po"' not in src, "arm po is already an arm of the driver"  # job 055: the name 2q was the bicubic arm
edits = [  # (old, new): each old text is in the driver exactly once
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
compile(src, "drive_t1487p.py", "exec")
open(sys.argv[2], "w").write(src)
PY
mv $R/job/drive_t1487p.py.new $R/job/drive_t1487p.py
sed -e 's/drive_t1487\.py/drive_t1487p.py/' -e 's/v1th | v1tl |/v1th | v1tl | v1tp |/' \
  -e "s/MINIMAX_H3_CHROMA_RAMP_TRIM CI SLURM_JOB_ID/MINIMAX_H3_CHROMA_RAMP_TRIM $K CI SLURM_JOB_ID/" \
  -e '/^\[ "\$LABEL" != v1tl \]/a [ "$LABEL" != v1tp ] || SHA=$(head -c 40 "$D/P0C.sha")  # label v1tp: the second commit (form p0c)' \
  $R/job/run1487.sh > $R/job/run1487p.sh.new
grep -q "MINIMAX_H3_CHROMA_RAMP_TRIM $K CI SLURM_JOB_ID" $R/job/run1487p.sh.new && grep -q '^\[ "\$LABEL" != v1tp \]' $R/job/run1487p.sh.new &&
  grep -q 'v1tl | v1tp |.*drive_t1487p.py' $R/job/run1487p.sh.new || { echo "PREPP0C1487 run1487p.sh did not take its edits"; exit 3; }
mv $R/job/run1487p.sh.new $R/job/run1487p.sh
echo "PREPP0C1487 ok: tree $(cat $T/COMMIT); job $(ls $R/job | tr '\n' ' ')"
