#!/bin/bash
# t1783, blx04 side: stage jobs 5 and 6 on yyz2-d30u08 (CPU and disk only, under the lane's FastH3 folder): the tree
# of commit 3eac3ce13fc9 (the full forwards of the split step the sound rows of a request with a reference
# soundtrack), hard-linked on the box against tree-264031bf5552 (3 files differ); the job script that names it; the
# driver; job5.procs, job6.procs, job6b.procs; cases.json with the prompts of the man and the woman scene; both
# scenes' start + last picture as png (the decoded pixels of private/voice-ref/set and set-woman, 1344x768). The
# model files and both voice recordings are on the box. Not while a device job holds the box's lock (lane rule 4):
# go5-1783.sh calls it under `ttp lock --cpu yyz2-d30u08`. Usage: stage5-1783.sh
set -eo pipefail
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1783; P=$G/tt-project
S=/home/smarton/fasth3/data/split-voice/stage; CIN=/home/smarton/fasth3/data/t1431
SET=/home/smarton/fasth3/private/voice-ref/set; SETW=/home/smarton/fasth3/private/voice-ref/set-woman
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; BASE=tree-264031bf5552; K=a29b7b89691c
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
C=$(git -C $G rev-parse --verify "3eac3ce13fc9^{commit}")
# the box's build serves the tree only if nothing but the dispatch kernel fix 7521c0d87053 lies between them
n=$(git -C $G diff --name-only $K $C -- ttnn tt_metal runtime | grep -vc '^tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp$' || true)
[ "$n" = 0 ] || { echo "stage5: $C changes ttnn, tt_metal or runtime against build $K beyond the dispatch kernel fix"; exit 3; }
PROCS="job5.procs job6.procs job6b.procs"
for f in $P/t1783/drive1783.py $P/t1783/job1783.sh $CIN/cases.json $SET/first.jpg $SET/last.jpg $SET/prompt.txt \
  $SETW/first.jpg $SETW/last.jpg $SETW/prompt.txt $S/in/t1783/job4.procs; do
  [ -s $f ] || { echo "stage5: missing $f"; exit 3; }
done
for p in $PROCS; do [ -s $P/t1783/$p ] || { echo "stage5: missing $p"; exit 3; }; done
grep -q "W=\$T/tree-${C:0:12};" $P/t1783/job1783.sh || { echo "stage5: job1783.sh does not name tree-${C:0:12}"; exit 3; }
W=$S/tree-${C:0:12}
if [ ! -e $W/COMMIT ]; then
  rm -rf $W.new; mkdir -p $W.new
  git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $K > $W.new/BUILD; echo $C > $W.new/COMMIT; mv $W.new $W
fi
# the base tree's times on every file: with equal content (-c) and equal times the box hard-links, nothing is copied
TS=$($SSH $BOX stat -c %Y $T/$BASE/pytest.ini); case $TS in ''|*[!0-9]*) echo "stage5: no time from $T/$BASE"; exit 3 ;; esac
find $W -exec touch -h -d @$TS {} +
rm -rf $S/in5; mkdir -p $S/in5/t1783/frames $S/bin
cp $P/t1783/drive1783.py $S/in5/t1783/
for p in $PROCS; do cp $P/t1783/$p $S/in5/t1783/; cp $P/t1783/$p $S/in/t1783/; done   # chain1783.sh compares with $S/in
cp $P/t1783/job1783.sh $S/bin/; chmod 755 $S/bin/job1783.sh
/home/smarton/fasth3/tt-metal/python_env/bin/python - $CIN/cases.json $SET $SETW $S/in5/t1783 <<'PY'
import json, sys
from PIL import Image
cases = json.load(open(sys.argv[1])); assert "man" not in cases and "wom" not in cases
for case, folder in (("man", sys.argv[2]), ("wom", sys.argv[3])):
    cases[case] = {"video_prompt": open(folder + "/prompt.txt").read().strip()}
    for n in ("first", "last"):
        im = Image.open(f"{folder}/{n}.jpg").convert("RGB"); assert im.size == (1344, 768), im.size
        im.save(f"{sys.argv[4]}/frames/{case}-{n}.png")
json.dump(cases, open(sys.argv[4] + "/cases.json", "w"), indent=1, ensure_ascii=False)
print("stage5: cases", sorted(cases), "| prompts", len(cases["man"]["video_prompt"]), len(cases["wom"]["video_prompt"]), "chars")
PY
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
"${RS[@]}" -c --link-dest=$T/$BASE --stats $W/ $BOX:$T/tree-${C:0:12}/ | grep -E 'Total transferred file size|Number of regular files transferred|Total bytes sent'
"${RS[@]}" -c $S/in5/t1783 $BOX:$T/in/; "${RS[@]}" -c $S/bin/job1783.sh $BOX:$T/bin/
L="in/t1783/drive1783.py in/t1783/job5.procs in/t1783/job6.procs in/t1783/job6b.procs in/t1783/cases.json in/t1783/frames/man-first.png in/t1783/frames/man-last.png in/t1783/frames/wom-first.png in/t1783/frames/wom-last.png bin/job1783.sh"
$SSH $BOX "cd $T && cat tree-${C:0:12}/COMMIT tree-${C:0:12}/BUILD && nice -n 19 sha256sum $L | cut -c1-16,65-200; ls -l in/t1783/frames/ex4-first.png t1756/in-man/voiceA-ref-l18.wav t1756/in-man/voiceB-ref-l18.wav | cut -c1-130; nice -n 19 sha256sum t1756/in-man/voiceB-ref-l18.wav | cut -c1-16; du -sh --apparent-size tree-${C:0:12} | cut -f1"
echo "blx04 side:"; (cd $S && sha256sum in5/t1783/drive1783.py in5/t1783/job5.procs in5/t1783/job6.procs in5/t1783/job6b.procs in5/t1783/cases.json in5/t1783/frames/man-first.png in5/t1783/frames/man-last.png in5/t1783/frames/wom-first.png in5/t1783/frames/wom-last.png bin/job1783.sh | cut -c1-16,65-200)
echo "stage5: done"
