#!/bin/bash
# prep1520.sh: stages task 1520's device jobs under /home/smarton/fasth3/data/t1520. CPU only; run it through
# harness/bin/fasth3-cpu. Run it again at will. prep1519.sh's form:
#  - the tree of the commit in HEAD.sha beside this script, by git archive from the worktree t1520, as
#    tree-<sha12> with a COMMIT file. A later HEAD.sha adds a tree folder; the earlier ones stay.
#  - reflink copies of task 1482's dit_cache and jit (a finished task; refused while anything under them changed
#    in the last 5 minutes). Copied once: a second run keeps what is there.
#  - cases.json (case ex4) from task 1253, and its three ex4 start pictures (1344x768, 768x1344, 768x768).
# The driver and the run script are not copied: the jobs run them from this folder.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1520
S=/home/smarton/fasth3/data/t1482; C=/home/smarton/fasth3/data/t1253; R=/home/smarton/fasth3/data/t1520
SHA=$(head -c 40 "$D/HEAD.sha"); [ ${#SHA} = 40 ] || { echo "PREP1520 no commit in $D/HEAD.sha"; exit 3; }
T=$R/tree-${SHA:0:12}; PIPE=$T/models/tt_dit/pipelines/minimax_h3
mkdir -p $R/tmp $R/out $R/frames
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1520 $T is not a tree of $SHA"; exit 3; }
grep -q '^CHROMA_RAMP_TRIM_ENV = "MINIMAX_H3_CHROMA_RAMP_TRIM"' $PIPE/policy.py &&
  grep -q '^CHROMA_PICTURE_REF_ENV = "MINIMAX_H3_CHROMA_PICTURE_REF"' $PIPE/policy.py &&
  grep -q '^    def _decode_on_frames(' $PIPE/pipeline_minimax_h3.py ||
  { echo "PREP1520 the tree at $T has no colour trim (its two keys, the decode hook)"; exit 3; }
for d in dit_cache jit; do
  if [ ! -e $R/$d ]; then
    [ -d $S/$d ] || { echo "PREP1520 no $S/$d to copy"; exit 3; }
    [ -z "$(find $S/$d -mmin -5 -print -quit)" ] || { echo "PREP1520 $S/$d changed in the last 5 minutes: not copied"; exit 3; }
    rm -rf $R/$d.part; cp -a --reflink=auto $S/$d $R/$d.part; mv $R/$d.part $R/$d
  fi
done
find $R/dit_cache -name '*.lock' -delete
[ -z "$(find $R/dit_cache $R/jit -xtype l -print -quit)" ] || { echo "PREP1520 broken link under dit_cache or jit"; exit 3; }
for f in ex4-first-1344x768.png ex4-first-768x1344.png ex4-first-768x768.png; do
  cp -n $C/frames/$f $R/frames/$f; [ -s $R/frames/$f ] || { echo "PREP1520 no start picture $f"; exit 3; }
done
cmp -s $C/cases.json $R/cases.json || cp $C/cases.json $R/cases.json
python3 -I -c 'import json, sys; assert json.load(open(sys.argv[1]))["ex4"]["video_prompt"]' $R/cases.json ||
  { echo "PREP1520 $R/cases.json has no case ex4"; exit 3; }
cells=$(sed -n '/^CHROMA_RAMP_TRIM: /,/^}/p' $PIPE/policy.py | grep -cE '^ +\([0-9]+, [0-9]+, [0-9]+, 8, [0-9]+, [0-9]+, 3\),' || true)
echo "PREP1520 ok: tree $(cat $T/COMMIT) lists $cells trimmed shapes; caches from $S; $(ls $R | tr '\n' ' '); frames $(ls $R/frames | tr '\n' ' ')"
