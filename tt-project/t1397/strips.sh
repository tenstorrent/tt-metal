#!/bin/bash
# strips.sh (task 1397): the four frame-difference strips of the look, seed 44, chunk starts F=68 and F=153,
# windows sign and leaves, gain 16. OFF in a row = frames the FILE holds ahead of the decode's frame 0
# (strips.py decodes with -vsync 0): TT Console 0, its second generation 0, ours at TT Console's settings
# (.ttc.mp4, 244 frames, first frame twice) 1, ours as served (243 frames) 0.
set -u
cd /home/smarton/fasth3/tt-metal
B=/home/smarton/chat-run/cb/b1
E=/home/smarton/fasth3/data/t1397/enc
O=/home/smarton/fasth3/private/decode-joins
for F in 68 153; do
  for W in sign leaves; do
    tt-project/harness/bin/fasth3-cpu python_env/bin/python3 -I tt-project/t1397/strips.py "$O/strips-1397-s44-F$F-$W.png" "$F" "$W" 16 \
      "TT Console as it is|x264 superfast film|crf23 B3 gen1:0:$B/ttc-s44.mp4" \
      "TT Console 2nd generation|same settings gen2:0:$E/ttc-s44.gen2.mp4" \
      "HyperFlow ours|at TT Console's settings|crf17 B0 > crf23 B3 gen2:1:$E/hf-s44.ttc.mp4" \
      "LightX2V ours|at TT Console's settings|crf17 B0 > crf23 B3 gen2:1:$E/lx-s44.ttc.mp4" \
      "HyperFlow ours as served|x264 veryfast crf17 B0 gen1:0:$B/hf-s44.mp4" \
      "LightX2V ours as served|x264 veryfast crf17 B0 gen1:0:$B/lx-s44.mp4"
  done
done
