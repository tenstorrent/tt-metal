#!/bin/bash
# prep1487.sh: stages the confirm job's inputs under /home/smarton/fasth3/data/t1487 (RULE.txt addendum of
# 00:33 PST 12-08: fresh ErosMax two-pass start-picture clips on the base tree). CPU only; run it through
# harness/bin/fasth3-cpu.
#  - the tree of the commit in HEAD.sha beside this script (git archive, as task 1482's prepland does it);
#  - reflink copies of task 1482's dit_cache and jit;
#  - start pictures: ex4 (the hedgehog), fa (frame 0 of our face text clip), mo (frame 0 of our tracking text clip);
#  - cases.json: the three prompts (ex4 from task 1482's file, fa and mo from task 1448's);
#  - job/: the device driver and its run script. Both are task 1482's files at its commit DRV, with the name 1482
#    replaced by 1487 and the driver's case list (ex4|ex1|ex2) replaced by (ex4|fa|mo); nothing else changes, so
#    no copy of them is kept on this branch.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); G=/home/smarton/fasth3/tt-metal
S=/home/smarton/fasth3/data/t1482; R=/home/smarton/fasth3/data/t1487; DRV=4091f610860cd876f300f1b131090fed9cc997ec
P=/home/smarton/fasth3/private/fast-vs-full
SHA=$(head -c 40 "$D/HEAD.sha"); T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out $R/frames $R/job
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
for d in dit_cache jit; do
  if [ ! -e $R/$d ]; then rm -rf $R/$d.part; cp -a --reflink=auto $S/$d $R/$d.part; mv $R/$d.part $R/$d; fi
done
find $R/dit_cache -name '*.lock' -delete
[ -z "$(find $R/dit_cache $R/jit -xtype l -print -quit)" ] || { echo "PREP1487 broken link under dit_cache or jit"; exit 3; }
for f in ex4-first.png ex4-last.png ex4-ref.png; do cp -n $S/frames/$f $R/frames/$f; done
first_frame() {  # <case> <mp4>: frame 0 of one of our own text clips as the start picture
  [ -s $R/frames/$1-first.png ] || ffmpeg -v error -y -i $2 -frames:v 1 $R/frames/$1-first.png
}
first_frame fa $P/headturn/face/clips/srv-fat-10-f8r3-2p-s44-raw.mp4
first_frame mo $P/clips/srv-mot-10-f8-2p-s44-raw.mp4
python3 -I - $S/cases.json /home/smarton/fasth3/data/t1448/cases.json $R/cases.json <<'PY'
import hashlib, json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
out = {"ex4": a["ex4"]}
for k in ("fa", "mo"):
    t = b[k]["video_prompt"]
    out[k] = {"video_prompt": t, "chars": len(t), "sha256": hashlib.sha256(t.encode()).hexdigest()}
json.dump(out, open(sys.argv[3], "w"), indent=1)
PY
git -C $G show $DRV:tt-project/t1482/drive_t1482.py | sed -e 's/1482/1487/g' -e 's/(ex4|ex1|ex2)(s|fl)/(ex4|fa|mo)(s|fl)/' > $R/job/drive_t1487.py.new
git -C $G show $DRV:tt-project/t1482/run1482.sh | sed -e 's/1482/1487/g' > $R/job/run1487.sh.new
grep -q '(ex4|fa|mo)(s|fl)' $R/job/drive_t1487.py.new || { echo "PREP1487 the driver's case list did not change"; exit 3; }
for f in drive_t1487.py run1487.sh; do mv $R/job/$f.new $R/job/$f; done
cp $D/HEAD.sha $R/job/HEAD.sha
echo "PREP1487 ok: tree $(cat $T/COMMIT); $(ls $R | tr '\n' ' '); frames $(ls $R/frames | tr '\n' ' ')"
