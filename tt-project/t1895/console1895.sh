#!/bin/bash
echo "$0: STOP: yyz2-d30u08 is no longer ours (owner's word, 2026-12-15, message id 6290). This script names that box: give it a new box before it runs." >&2; exit 3
# task 1895: the Console line of the flicker rule on one named encode (diagnostic only, no pass line).
# The four ex4 cohort clips (dense twin and arm, seeds 45 and 46) are encoded from the job's raw yuv420p frames with
# task 1792's encoder in mode crf23 (libx264 defaults, crf 23: the encode of TT Console's clips, as task 1883 used
# it), then read with task 1883's flickfair1883.py beside the Console LightX2V ex4 clips (other content: own blocks).
# CPU only, on the project host through fasth3-cpu (one process, 4 threads, nice 19). No device, no model, no render.
set -u
R=/home/smarton/fasth3/tt-metal
A=/home/smarton/fasth3/data/flash-sol/a-fl-acceptance
K=/mnt/raid/smarton/fasth3-d30u08/t1895
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
C=/home/smarton/fasth3/data/console-lines/clips
O=$A/diag/crf23
mkdir -p $O/yuv
say() { echo "[console1895 $(date -u +%FT%TZ)] $*"; }
for s in 45 46; do for d in 5 0; do
  n=t1895ex4-served-ex4s-n243-f6-e-s$s-d$d
  [ -s $O/$n-crf23.mp4 ] && { say "$n-crf23.mp4 is here"; continue; }
  rsync -e "ssh -o BatchMode=yes -o ConnectTimeout=12" --partial yyz2-d30u08:$K/out/t1895ex4-served/frames/$n.yuv $O/yuv/ || { say "copy of $n.yuv failed"; exit 1; }
  $R/tt-project/harness/bin/fasth3-cpu $PY -I $R/tt-project/t1792/enc1792.py --yuv $O/yuv/$n.yuv --size 1344x768 \
    --out $O/$n-crf23.tmp.mp4 --mode crf23 || { say "encode of $n failed"; exit 1; }
  mv $O/$n-crf23.tmp.mp4 $O/$n-crf23.mp4; rm -f $O/yuv/$n.yuv
  say "$n-crf23.mp4 made"
done; done
rmdir $O/yuv 2>/dev/null
sha256sum $O/*-crf23.mp4 > $O/sha256.txt
for s in 45 46; do
  p=$O/t1895ex4-served-ex4s-n243-f6-e-s$s
  $R/tt-project/harness/bin/fasth3-cpu $PY -I $R/tt-project/t1883/flickfair1883.py --clip D=$p-d5-crf23.mp4 --clip A=$p-d0-crf23.mp4 \
    --other console42=$C/ttc-lx-ex4s-e-s42/ttc-lx-ex4s-e-s42.mp4 --other console43=$C/ttc-lx-ex4s-e-s43/ttc-lx-ex4s-e-s43.mp4 \
    --other console44=$C/ttc-lx-ex4s-e-s44/ttc-lx-ex4s-e-s44.mp4 \
    --label "t1895 ex4-s$s at x264 defaults crf 23 (enc1792.py crf23), Console LightX2V ex4 as delivered" \
    --out $A/diag/console-ex4-s$s-crf23.json > $A/diag/console-ex4-s$s-crf23.txt 2>$A/diag/console-ex4-s$s-crf23.err \
    || { say "flickfair s$s failed"; tail -n 5 $A/diag/console-ex4-s$s-crf23.err; exit 1; }
  say "flickfair s$s done"
done
say "CONSOLE1895 DONE"
