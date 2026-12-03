#!/bin/bash
# read1200.sh ROW CLIP.mp4 LABEL: one new clip of task #1200 read beside the two known legs (main job 334, ours all
# off job 226) by the model accuracy method (task #1186's read1186.sh, for this task). CPU only, one process at a time
# through fasth3-cpu, python -I from the task's tmp folder. Opens clips only; RULE.txt exists first and is checked.
# Writes under /home/smarton/fasth3/private/sulphur3/hf8-cause/: read/ROW-*.txt and .json (numbers),
# diff/fd-<clip>.mp4 (frame-difference video), tcrop/ (temporal crops) and tcrop/read/ (reading sheets, whole-frame
# sheets, the legs' sheets). Ends with read/ROW.done. A model run reads the sheets and gives the verdict.
set -uo pipefail
ROW=$1; CLIP=$2; LABEL=$3
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1200; S=/home/smarton/fasth3/private/sulphur3; O=$S/hf8-cause
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
MAIN=${MAIN1200:-$S/hf8-main/s3hf-ex4s-10-f8-e-s44.mp4}   # the second seed reads against its own main clip
OURS=${OURS1200:-$S/clips/s3hf-ex4s-10-f8-d-s44.mp4}
PIC=/home/smarton/fasth3/data/t1186/frames/ex4-first.png
[ -s "$CLIP" ] || { echo "read1200: no clip at $CLIP"; exit 3; }
[ "$(sha256sum < $O/RULE.txt | cut -c1-64)" = 0565f001f74870fff01b43460f44f38a6cbdd802cf14cb74c08b326fe24111f6 ] || { echo "read1200: RULE.txt changed"; exit 4; }
R=$O/read
mkdir -p $R $O/diff $O/tcrop/read /home/smarton/fasth3/data/t1200/tmp
cd /home/smarton/fasth3/data/t1200/tmp || exit 5
export TTP_TASK_ID=1200
n=$(basename $CLIP .mp4)
rc=0
step() { local name=$1; shift; echo "== $ROW $name: $(TZ=America/Los_Angeles date '+%H:%M PST')"; "$@" > $R/$ROW-$name.txt 2>&1 || { echo "   $name failed (rc $?): $(tail -3 $R/$ROW-$name.txt)"; rc=1; }; }

step banner $CPU $PY -I $D/banner1200.py $R/$ROW-banner.json $CLIP $MAIN $OURS
# the crops: the lettering at frame 60, the rule's frames 117-124 and 200-207, and 8 frames around the new clip's own mid
STARTS=$($PY -I - $R/$ROW-banner.json <<'PYEOF'
import json, sys
starts = [60, 117, 200]
try:
    rows = json.load(open(sys.argv[1]))
    for w in rows[0]["windows"].values():
        if w["mid"] is not None and w["mid"] - 4 not in starts and 60 <= w["mid"] - 4 <= rows[0]["frames"] - 10:
            starts.append(w["mid"] - 4)
except Exception:
    pass
print(" ".join(map(str, starts)))
PYEOF
)
step tcrop $CPU $PY -I $D/tcrop1200.py --row=$ROW "--arm=$LABEL=$CLIP" $STARTS
step sheet $CPU $PY -I $D/sheet1200.py --row=$ROW "--arm=$LABEL=$CLIP"
step legs-main $CPU $PY -I $D/legs1200.py $CLIP $MAIN $O/tcrop/read/$ROW-legs-vs-main.jpg
step legs-226 $CPU $PY -I $D/legs1200.py $CLIP $OURS $O/tcrop/read/$ROW-legs-vs-226.jpg
step diff $CPU $PY -I $D/diff1200.py $CLIP $O/diff/fd-$n.mp4
step first $CPU $PY -I /home/smarton/chat-run/first.py $CLIP $MAIN $OURS
step method $CPU $PY -I /home/smarton/chat-run/method.py $PIC $R/$ROW-method.json $CLIP $MAIN $OURS
echo "read1200: $ROW done rc=$rc starts '$STARTS' -> $R $(TZ=America/Los_Angeles date '+%H:%M PST')"
echo "rc=$rc starts=$STARTS" > $R/$ROW.done
exit $rc
