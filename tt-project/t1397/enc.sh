#!/bin/bash
# task 1397: re-encodes for the decode-join read under one export. CPU only, one ffmpeg at a time through fasth3-cpu.
# Reads /home/smarton/chat-run/cb/b1 and the lossless clips of tasks 1380 and 1124; writes only under /home/smarton/fasth3/data/t1397/enc.
# TT Console's settings (read from its three mp4s): x264 preset superfast, tune film, crf 23, 3 B-frames, yuv420p; no filter, no scale.
# Serving's settings on the morning of 12-05 (from our mp4s): veryfast crf 17, no B-frames, mbtree off.
set -u
ROOT=/home/smarton/fasth3/tt-metal
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
B1=/home/smarton/chat-run/cb/b1
E=/home/smarton/fasth3/data/t1397/enc
EM=/home/smarton/fasth3/data/t1380/out/full
L2=/home/smarton/fasth3/data/t1124/look2
FF="ffmpeg -hide_banner -loglevel error -nostdin -n"
TTC="-map 0:v:0 -an -c:v libx264 -preset superfast -tune film -crf 23 -pix_fmt yuv420p"
C17="-map 0:v:0 -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"
RAW="-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24"
run() { echo "ENC $(date +%H:%M:%S) ${!#}"; $CPU "$@" || echo "FAILED rc=$? ${!#}"; }
mkdir -p $E
# 1. ours, the six morning mp4s, at TT Console's settings
for c in hf-s42 hf-s43 hf-s44 lx-s42 lx-s43 lx-s44; do
  run $FF -i $B1/$c.mp4 $TTC -threads 4 $E/$c.ttc.mp4
done
# 2. control (a): TT Console's three mp4s once more with the same settings (second generation)
for s in 42 43 44; do
  run $FF -i $B1/ttc-s$s.mp4 $TTC -threads 4 $E/ttc-s$s.gen2.mp4
done
# 3. control (b): the encoder alone, from lossless frames. ErosMax 8+3 1344x768 (task 1380), three seeds
for s in 42 43 44; do
  y=$EM/full-ex4-10-text-s$s.yuv
  run $FF $RAW -i $y $TTC -threads 4 $E/em-s$s.L-ttc.mp4
  run $FF $RAW -i $y $C17 -threads 4 $E/em-s$s.L-c17.mp4
  run $FF -i $E/em-s$s.L-c17.mp4 $TTC -threads 4 $E/em-s$s.L-c17-ttc.mp4
done
#    HyperFlow as served, 448x256 lossless (task 1124), seed 44
run $FF -i $L2/hf.s-ex4-s44.lossless.mkv $TTC -threads 4 $E/hfs448.L-ttc.mp4
run $FF -i $L2/hf.s-ex4-s44.lossless.mkv $C17 -threads 4 $E/hfs448.L-c17.mp4
run $FF -i $E/hfs448.L-c17.mp4 $TTC -threads 4 $E/hfs448.L-c17-ttc.mp4
# 4. second views: thread count (TT Console used 24, the wrapper allows 4), and ours with the frame ahead of the decode dropped
run $FF -i $B1/hf-s44.mp4 $TTC -threads 1 $E/hf-s44.ttc-th1.mp4
for c in hf-s44 lx-s44; do
  run $FF -i $B1/$c.mp4 -vf "trim=start_frame=1,setpts=PTS-STARTPTS" $TTC -threads 4 $E/$c.ttc-drop1.mp4
done
echo "ENC done $(date +%H:%M:%S)"
ls -l $E
