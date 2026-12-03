#!/bin/bash
# read1186.sh [test]: the pair's read by the model accuracy method (task #1186 step 4). CPU only, one process at a
# time through fasth3-cpu, python -I from the task's tmp folder. Opens clips only; the rule (RULE.txt) exists first.
# Writes under /home/smarton/fasth3/private/sulphur3/hf8-main/: read/*.txt and *.json (numbers), diff/fd-*.mp4
# (frame-difference videos, the colour clips' encode), tcrop/ (temporal crops and whole-frame sheets).
# 'test' runs it without the main clip (the legs that exist), to check the scripts before the render.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1186; S=/home/smarton/fasth3/private/sulphur3; O=$S/hf8-main
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
MAIN=$O/s3hf-ex4s-10-f8-e-s44.mp4
OURS=$S/clips/s3hf-ex4s-10-f8-d-s44.mp4
OURS2=$O/s3hf-ex4s-10-f8-d2-s44.mp4
BASE=$S/clips/beside/hf-ex4-i2v-10s-s44.mp4
PIC=/home/smarton/fasth3/data/t1186/frames/ex4-first.png
R=$O/read; [ "${1:-}" = test ] && R=/home/smarton/fasth3/data/t1186/tmp/read-test
if [ "${1:-}" != test ] && [ ! -s $MAIN ]; then echo "read1186: no main clip at $MAIN"; exit 3; fi
[ "$(sha256sum < $O/RULE.txt | cut -c1-64)" = c47d83edba639a7fafaf064b29eeb6af9a7420d357dc49ae5e5bddeefee4bb40 ] || { echo "read1186: RULE.txt changed"; exit 4; }
mkdir -p $R $O/diff /home/smarton/fasth3/data/t1186/tmp
cd /home/smarton/fasth3/data/t1186/tmp || exit 5
CLIPS=(); for c in $MAIN $OURS $OURS2 $BASE; do [ -s $c ] && CLIPS+=($c); done
rc=0
step() { local name=$1; shift; echo "== $name: $(TZ=America/Los_Angeles date '+%H:%M PST')"; "$@" > $R/$name.txt 2>&1 || { echo "   $name failed (rc $?): $(tail -3 $R/$name.txt)"; rc=1; }; }

step banner $CPU $PY -I $D/banner1186.py $R/banner.json "${CLIPS[@]}"
for c in "${CLIPS[@]}"; do
  n=$(basename $c .mp4); step diff-$n $CPU $PY -I $D/diff1186.py $c $O/diff/fd-$n.mp4
done
# the crops: the lettering at frame 60, the rule's frames 117-124 and 200-207, and 8 frames around the main clip's own mid
STARTS=$($PY -I - $R/banner.json <<'PYEOF'
import json, sys
rows = json.load(open(sys.argv[1]))
starts = [60, 117, 200]
for w in rows[0]["windows"].values():
    if w["mid"] is not None and w["mid"] - 4 not in starts and 60 <= w["mid"] - 4 <= rows[0]["frames"] - 10:
        starts.append(w["mid"] - 4)
print(" ".join(map(str, starts)))
PYEOF
)
[ "${1:-}" = test ] && STARTS=117
step tcrop $CPU $PY -I $D/tcrop1186.py $STARTS
step sheet $CPU $PY -I $D/sheet1186.py
if [ -s $MAIN ]; then
  step legs-226 $CPU $PY -I $D/legs1186.py $MAIN $OURS $O/tcrop/read/legs-main-vs-226.jpg
  [ -s $OURS2 ] && step legs-today $CPU $PY -I $D/legs1186.py $MAIN $OURS2 $O/tcrop/read/legs-main-vs-today.jpg
  # the re-render reads weights main converted: it must still be job 226's clip, frame by frame
  [ -s $OURS2 ] && step legs-today-vs-226 $CPU $PY -I $D/legs1186.py $OURS2 $OURS $O/tcrop/read/legs-today-vs-226.jpg
fi
step first $CPU $PY -I /home/smarton/chat-run/first.py "${CLIPS[@]}"
step dark $CPU $PY -I /home/smarton/chat-run/dark.py $PIC "${CLIPS[@]}"
step method $CPU $PY -I /home/smarton/chat-run/method.py $PIC $R/method.json "${CLIPS[@]}"
echo "read1186: done rc=$rc starts '$STARTS' clips ${#CLIPS[@]} -> $R"
exit $rc
