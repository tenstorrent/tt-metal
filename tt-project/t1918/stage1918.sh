#!/bin/bash
# Task 1918: stages the job kit on yyz2-d30u08 (CPU only, no device): driver, job script, the ex1 start picture and
# video prompt (made on blx04 by tt-project/t1895/prep1895.py from serving's mode-matrix fixture ex1, read only
# there), the 6 s cut of task 1808's voice (cut on the box from /mnt/raid/smarton/fasth3-t1793/in/voice/voice.wav,
# read only there), the sums list the job checks before it opens anything, and job.env. Also brings task 1808's
# first.png to blx04 for the reader's look grid. May be run again.
# Files only under /mnt/raid/smarton/fasth3-d30u08/t1918 (machine ledger #10658).
set -eu
R=/home/smarton/fasth3/tt-metal
K=$R/tt-project/t1918
L=/home/smarton/fasth3/data/t1918
BX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1918
V=/mnt/raid/smarton/fasth3-t1793/in/voice
# task 1808's inputs as they were on the box at 21:40 UTC 12-14
V_VOICE=e5c8efda351bf96d154e3ef7dff513881b8185b7f60feb370e7ab3ff3bded888
V_FIRST=12f72f2657463a25a900cd55dc4194bb9ab6a07801cad703b2d08d07c6cec520
V_PROMPT=4644c0728519d50a9a2c90a4d674ffc1ccc63c2414eecf68cf16f69f08c8756b
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)
RS=(ttp copy -- rsync -a -c --partial --timeout=120 -e "ssh -o BatchMode=yes -o ConnectTimeout=15")
s() { sha256sum < "$1" | cut -c1-64; }
ttp occupancy $BX --step test > /dev/null || { echo "stage1918: occupancy says stay off $BX"; exit 75; }
[ -s $L/in/frames/ex1-first.png ] && [ -s $L/in/cases1895.json ] || { echo "stage1918: run prep1895.py first (NOTES.md)"; exit 2; }
cp -p $L/in/frames/ex1-first.png $L/in/ex1-first.png
$R/tt-project/harness/bin/fasth3-cpu $R/python_env/bin/python -c "
import json, sys
open(sys.argv[2], 'w').write(json.load(open(sys.argv[1]))['ex1']['video_prompt'].strip() + '\n')" $L/in/cases1895.json $L/in/ex1-prompt.txt
"${SSH[@]}" $BX "mkdir -p $Q/bin $Q/in $Q/out $Q/home $Q/cwd $Q/rc"
"${RS[@]}" $K/drive1918.py $K/box/job1918.sh $K/box/cut6.py $BX:$Q/bin/
"${RS[@]}" $L/in/ex1-first.png $L/in/ex1-prompt.txt $BX:$Q/in/
"${SSH[@]}" $BX "cd $Q/in && nice -n 19 $T/venv/bin/python -I $Q/bin/cut6.py $V/voice.wav voice6.wav.new 6 && mv voice6.wav.new voice6.wav && sha256sum $V/voice.wav $V/first.png $V/prompt.txt $Q/in/voice6.wav" > $L/box.sha256.new
mv $L/box.sha256.new $L/box.sha256
cat $L/box.sha256
grep -q "^$V_VOICE  $V/voice.wav\$" $L/box.sha256 || { echo "stage1918: task 1808's voice.wav is not the file on record"; exit 3; }
grep -q "^$V_FIRST  $V/first.png\$" $L/box.sha256 || { echo "stage1918: task 1808's first.png is not the file on record"; exit 3; }
grep -q "^$V_PROMPT  $V/prompt.txt\$" $L/box.sha256 || { echo "stage1918: task 1808's prompt.txt is not the file on record"; exit 3; }
new=$(grep "  $Q/in/voice6.wav\$" $L/box.sha256 | cut -c1-64)
old=$(grep "  $Q/in/voice6.wav\$" $K/job1918.sha256 2> /dev/null | cut -c1-64 || true)
[ -z "$old" ] || [ "$old" = "$new" ] || { echo "stage1918: the 6 s cut changed ($old -> $new)"; exit 3; }
{
  echo "$(s $K/drive1918.py)  $Q/bin/drive1918.py"
  echo "$(s $K/box/job1918.sh)  $Q/bin/job1918.sh"
  echo "$(s $L/in/ex1-first.png)  $Q/in/ex1-first.png"
  echo "$(s $L/in/ex1-prompt.txt)  $Q/in/ex1-prompt.txt"
  grep -E '^[0-9a-f]{64}  /' $L/box.sha256
} > $K/job1918.sha256
"${RS[@]}" $K/job1918.sha256 $BX:$Q/
"${SSH[@]}" $BX "echo TT_METAL_HOME=$T/build-a29b7b89691c > $Q/job.env.new && mv $Q/job.env.new $Q/job.env && sha256sum -c --quiet $Q/job1918.sha256 && echo SUMS-OK-ON-THE-BOX && cat $Q/job.env && ls $Q $Q/bin $Q/in | tr '\n' ' '"
echo
"${RS[@]}" $BX:$V/first.png $L/in/t1808-first.png
[ "$(s $L/in/t1808-first.png)" = $V_FIRST ] || { echo "stage1918: the copy of task 1808's first.png differs"; exit 3; }
echo "STAGED: $Q (tree $T/tree-c1386094baad, build $T/build-a29b7b89691c); sums in $K/job1918.sha256"
