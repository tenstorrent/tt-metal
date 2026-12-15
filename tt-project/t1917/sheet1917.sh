#!/bin/bash
# task 1917: the side-by-side sheet of lxr-fl (device, the authors' fp32 run, their half-precision run R3) and the
# pixel rows of the half-precision run. CPU only: the sheet is built on yyz2-d30u08 at nice 19 on CPUs 60-63, where
# the device's raw decode and the fp32 frames are. Safe to run again: it copies only what is not there yet.
#   sheet1917.sh          the sheet with the columns that exist (the half-precision column once R3 has its frames)
# Codes: 0 sheet written (its last line says with or without the half-precision column), 4 a copy failed,
# 5 the sheet tool failed.
# Writes: /home/smarton/fasth3/private/t1917/sheet-lxr-fl{,-window}.jpg, sheet-lxr-fl.txt, pix-r3-half.txt;
# /home/smarton/fasth3/data/t1917/r3/frames (R3's PNG frames, about 0.5 GB); on yyz2-d30u08 $Q/bin/sheet1917.py,
# $Q/in/cpu-bf16/frames, $Q/out/sheet.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-d30u08/t1917; PY=/mnt/raid/smarton/fasth3-d30u08/venv/bin/python
SH=yyz2-c21u08; SD=/mnt/raid/smarton/fasth3-c21u08/cpu1917/ref-lxr-fl-s44-bf16
P=/home/smarton/fasth3/private/t1917; L=/home/smarton/fasth3/data/t1917/r3
FP=/mnt/raid/smarton/fasth3-d30u08/t1908/in/a44/cpu-frames; DEV=$Q/out/j2a/frames-first-ref2v.npy
S="ssh -o BatchMode=yes -o ConnectTimeout=25"
say() { echo "sheet1917: $(TZ=America/Los_Angeles date +%H:%M) PST $*"; }

h=$(sha256sum < tt-project/t1917/sheet1917.py | cut -c1-64)
r=$(timeout 60 $S $BOX "mkdir -p $Q/out/sheet; sha256sum < $Q/bin/sheet1917.py 2>/dev/null | cut -c1-64")
if [ "$r" != "$h" ]; then
  timeout 300 ttp copy -- rsync -a tt-project/t1917/sheet1917.py $BOX:$Q/bin/sheet1917.py > /dev/null 2>&1 || { say "the copy of the sheet tool failed"; exit 4; }
  r=$(timeout 60 $S $BOX "sha256sum < $Q/bin/sheet1917.py | cut -c1-64")
  [ "$r" = "$h" ] || { say "the sheet tool on $BOX differs from ours"; exit 4; }
fi

# R3's frames: there once its decode has written the last frame and the two clips after it
HALF=
n=$(timeout 60 $S $BOX "ls $Q/in/cpu-bf16/frames 2>/dev/null | grep -c '^[0-9][0-9][0-9][0-9].png$'")
if [ "${n:-0}" != 243 ]; then
  m=$(timeout 60 $S $SH "{ [ -s $SD/cpu.mp4 ] || grep -q ' done: ' $SD/run.log; } && ls $SD/frames 2>/dev/null | grep -c '^[0-9][0-9][0-9][0-9].png$'")
  if [ "${m:-0}" = 243 ]; then
    mkdir -p $L/frames
    timeout 1500 ttp copy -- rsync -a "--rsync-path=nice -n 19 rsync" $SH:$SD/frames/ $L/frames/ > /dev/null 2>&1 || { say "the copy of R3's frames from $SH failed"; exit 4; }
    timeout 1500 ttp copy -- rsync -a "--rsync-path=nice -n 19 rsync" $L/frames/ $BOX:$Q/in/cpu-bf16/frames/ > /dev/null 2>&1 || { say "the copy of R3's frames to $BOX failed"; exit 4; }
    a=$(cd $L/frames && cat [0-9][0-9][0-9][0-9].png | sha256sum | cut -c1-64)
    b=$(timeout 120 $S $BOX "cd $Q/in/cpu-bf16/frames && cat [0-9][0-9][0-9][0-9].png | sha256sum | cut -c1-64")
    [ "$a" = "$b" ] || { say "R3's frames on $BOX differ from the copy here"; exit 4; }
    n=243
  else
    say "R3 has no finished decode yet (frames on $SH: ${m:-none}): the sheet gets two columns"
  fi
fi
[ "${n:-0}" = 243 ] && HALF="--half $Q/in/cpu-bf16/frames"

T="lxr-fl: LightX2V, reference pictures + first and last picture, seed 44, 243 frames, 1344x768, 4 forwards"
timeout 280 $S $BOX "cd $Q && taskset -c 60-63 nice -n 19 $PY bin/sheet1917.py --dev $DEV --fp32 $FP $HALF --out out/sheet/sheet-lxr-fl.jpg --title '$T' > out/sheet/sheet-lxr-fl.txt 2>&1 \
  && taskset -c 60-63 nice -n 19 $PY bin/sheet1917.py --dev $DEV --fp32 $FP $HALF --out out/sheet/sheet-lxr-fl-window.jpg --crop ${CROP:-448,192,448,256} --frames ${WFRAMES:-0,24,60,120,180,242} --title '$T' > out/sheet/sheet-lxr-fl-window.txt 2>&1" \
  || { say "the sheet tool failed: $BOX:$Q/out/sheet/sheet-lxr-fl*.txt"; timeout 60 $S $BOX "tail -5 $Q/out/sheet/sheet-lxr-fl.txt $Q/out/sheet/sheet-lxr-fl-window.txt" 2>&1 | cut -c1-300; exit 5; }
if [ -n "$HALF" ]; then  # the pixel rows of the half-precision run, the measure of every pixel row here
  timeout 280 $S $BOX "cd $Q && taskset -c 60-63 nice -n 19 $PY bin/pix1917.py in/cpu-bf16/frames $FP 'half precision against fp32' > out/sheet/pix-r3-half.txt 2>&1" \
    || say "the pixel rows of the half-precision run failed: $BOX:$Q/out/sheet/pix-r3-half.txt"
fi
timeout 600 ttp copy -- rsync -a $BOX:$Q/out/sheet/ $P/sheet/ > /dev/null 2>&1 || { say "the copy of the sheet from $BOX failed"; exit 4; }
cp $P/sheet/sheet-lxr-fl.jpg $P/sheet/sheet-lxr-fl-window.jpg $P/sheet/sheet-lxr-fl.txt $P/ || exit 4
[ -s $P/sheet/pix-r3-half.txt ] && cp $P/sheet/pix-r3-half.txt $P/
tail -1 $P/sheet-lxr-fl.txt | cut -c1-300
W=without; [ -n "$HALF" ] && W=with
say "sheet written: $P/sheet-lxr-fl.jpg, $P/sheet-lxr-fl-window.jpg ($W the half-precision column)"
