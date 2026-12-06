#!/bin/bash
# task 1397, second view: our six morning mp4s at TT Console's settings with their 243 frames passed through (-vsync 0).
# Why: aligncheck.py showed that the served mp4s hold 243 frames and that ffmpeg's default frame sync repeats the first
# one, so enc.sh's *.ttc.mp4 hold 244 frames (the first twice) and its *-drop1 clips hold decode frames 1..242.
# CPU only, one ffmpeg at a time through fasth3-cpu; writes only under /home/smarton/fasth3/data/t1397/enc.
set -u
ROOT=/home/smarton/fasth3/tt-metal
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
B1=/home/smarton/chat-run/cb/b1
E=/home/smarton/fasth3/data/t1397/enc
FF="ffmpeg -hide_banner -loglevel error -nostdin -n"
TTC="-map 0:v:0 -an -c:v libx264 -preset superfast -tune film -crf 23 -pix_fmt yuv420p"
for c in hf-s42 hf-s43 hf-s44 lx-s42 lx-s43 lx-s44; do
  echo "ENC $(date +%H:%M:%S) $c.ttc-p243"
  $CPU $FF -i $B1/$c.mp4 -vsync 0 $TTC -threads 4 $E/$c.ttc-p243.mp4 || echo "FAILED rc=$? $c"
done
echo "ENC2 done $(date +%H:%M:%S)"
ls -l $E | grep p243
