#!/bin/bash
# t1783, blx04 side: stage job 3's small inputs on yyz2-d30u08 (CPU and disk only, under in/t1783 of the lane's
# FastH3 folder): the driver with the case `man` in its token, job3.procs, cases.json with the man scene's prompt
# added (the ex entries unchanged), and the man scene's start + last picture as png (the decoded pixels of
# private/voice-ref/set/first.jpg and last.jpg, 1344x768). The tree, the job script and the model files are on the
# box from stage1783.sh. Not while a device job holds the box's lock (lane rule 4): go3-1783.sh calls it under
# `ttp lock --cpu yyz2-d30u08`. Usage: stage3-1783.sh
set -eo pipefail
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1783; P=$G/tt-project
S=/home/smarton/fasth3/data/split-voice/stage; CIN=/home/smarton/fasth3/data/t1431
SET=/home/smarton/fasth3/private/voice-ref/set
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
for f in $P/t1783/drive1783.py $P/t1783/job3.procs $CIN/cases.json $SET/first.jpg $SET/last.jpg $SET/prompt.txt; do
  [ -s $f ] || { echo "stage3: missing $f"; exit 3; }
done
rm -rf $S/in3; mkdir -p $S/in3/t1783/frames
cp $P/t1783/drive1783.py $P/t1783/job3.procs $S/in3/t1783/
cp $P/t1783/job3.procs $S/in/t1783/   # chain1783.sh compares the procs file with this copy
/home/smarton/fasth3/tt-metal/python_env/bin/python - $CIN/cases.json $SET $S/in3/t1783 <<'PY'
import json, sys
from PIL import Image
cases = json.load(open(sys.argv[1])); assert "man" not in cases
cases["man"] = {"video_prompt": open(sys.argv[2] + "/prompt.txt").read().strip()}
json.dump(cases, open(sys.argv[3] + "/cases.json", "w"), indent=1, ensure_ascii=False)
for n in ("first", "last"):
    im = Image.open(f"{sys.argv[2]}/{n}.jpg").convert("RGB"); assert im.size == (1344, 768), im.size
    im.save(f"{sys.argv[3]}/frames/man-{n}.png")
print("stage3: cases", sorted(cases), "| man prompt", len(cases["man"]["video_prompt"]), "chars")
PY
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
"${RS[@]}" -c $S/in3/t1783 $BOX:$T/in/
$SSH $BOX "cd $T && nice -n 19 sha256sum in/t1783/drive1783.py in/t1783/job3.procs in/t1783/cases.json in/t1783/frames/man-first.png in/t1783/frames/man-last.png in/t1783/frames/ex4-first.png | cut -c1-16,65-200; ls -l t1756/in-man/voiceA-ref-l18.wav | cut -c1-120"
echo "blx04 side:"; (cd $S/in3 && sha256sum t1783/drive1783.py t1783/job3.procs t1783/cases.json t1783/frames/man-first.png t1783/frames/man-last.png | cut -c1-16,65-200)
echo "stage3: done"
