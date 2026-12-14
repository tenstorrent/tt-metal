#!/bin/bash
# Task 1905: build the kit under /home/smarton/fasth3/data/t1905/kit and copy it to the job folder on yyz2-d30u08.
# No device is opened. Inputs of the kit are already in $K/in: the owl pictures (task 1900's ex1) with this task's
# prompt (a man speaks off screen), the empty-room pictures (cut from our own clip tt-project/baselines/t19/
# conv_gen0.mp4, right of the man, mirrored) with the man's prompt, and the voice male3 at 32 kHz.
set -euo pipefail
BOX=yyz2-d30u08 T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1905 P=/home/smarton/fasth3/data/t1905 K=$P/kit
H=/home/smarton/fasth3/tt-metal/tt-project/t1905
SSH="timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15"
for f in $H/drive1905.py $H/box/r1905.sh $H/plan-eros.json $K/in/owl/first.jpg $K/in/owl/last.jpg $K/in/owl/prompt.txt \
  $K/in/room/first.jpg $K/in/room/last.jpg $K/in/room/prompt.txt $K/in/voices/male3.wav; do
  [ -s "$f" ] || { echo "stage1905: $f missing or empty"; exit 2; }
done
bash -n $H/box/r1905.sh
python3 -I -c 'import ast, json, sys; ast.parse(open(sys.argv[1]).read()); [json.load(open(p)) for p in sys.argv[2:]]' \
  $H/drive1905.py $H/plan-eros.json
[ "$($SSH $BOX hostname -s)" = bh-glx-803-d30u08 ] || { echo "stage1905: no route to $BOX"; exit 75; }
cp $H/drive1905.py $H/box/r1905.sh $H/plan-eros.json $K/
echo "TT_METAL_HOME=$T/build-a29b7b89691c" > $K/job.env
(cd $K && find . -type f ! -name DEV.sha256 | sort | xargs sha256sum > DEV.sha256)
[ "$(du -sm $K | cut -f1)" -lt 50 ] || { echo "stage1905: the kit is over 50 MB"; exit 2; }
$SSH $BOX "mkdir -p $Q"
timeout 280 ttp copy -- rsync -a --partial --timeout=120 -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "$K/" "$BOX:$Q/"
$SSH $BOX "cd $Q && sha256sum -c --quiet DEV.sha256 && echo staged: \$(wc -l < DEV.sha256) files in $Q"
