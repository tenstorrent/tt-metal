#!/bin/bash
# Task 1460: one look sheet of a side video (S | arm): six frames on the left, the difference of each to the frame
# before (absolute, times 8) on the right. Usage: look1460.sh <side.mp4> <out.jpg>. CPU only; run through fasth3-cpu.
set -u
in=$1; out=$2
sel="eq(n\,1)+eq(n\,60)+eq(n\,120)+eq(n\,180)+eq(n\,225)+eq(n\,241)"
ffmpeg -v error -y -i "$in" -filter_complex "[0:v]split[a][b];[a]select='$sel',scale=1024:-2,tile=1x6[fa];[b]tblend=all_mode=difference,lutyuv=y='clip(val*8,0,255)':u=128:v=128,select='$sel',scale=1024:-2,tile=1x6[fb];[fa][fb]hstack" -frames:v 1 -q:v 3 "$out" </dev/null
