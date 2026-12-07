#!/bin/bash
# Task 1418 pair clips, CPU only: ours beside Chili, each colour video over its frame-difference video, one file
# (2688x1536: left column ours, right column Chili). Diff videos and encode are page1418.sh's (run it first).
#   pair1418.sh <ours name> <chili name> [<ours name> <chili name> ...]   names as in clips/ without .mp4
#   e.g. pair1418.sh mys-ex4fs-10-Sk-s44-raw chlk-s44-re   ->  page/pair-mys-ex4fs-10-Sk-s44-vs-chlk-s44-re.mp4
set -u
G=/home/smarton/fasth3/tt-metal; CPU=$G/tt-project/harness/bin/fasth3-cpu
R=/home/smarton/fasth3/private/mystic-chili
X264="colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"
rc=0
while [ $# -ge 2 ]; do
  a=$1; b=$2; shift 2
  bash "$G/tt-project/t1418/page1418.sh" "$a" "$b" || { rc=1; continue; }
  an=${a%-raw}; bn=${b%-raw}; o=$R/page/pair-$an-vs-$bn.mp4
  [ -s "$o" ] || { "$CPU" ffmpeg -y -loglevel error -threads 4 -i "$R/clips/$a.mp4" -i "$R/clips/$b.mp4" -i "$R/diff/$an-diff.mp4" -i "$R/diff/$bn-diff.mp4" \
      -filter_complex "[0:v][1:v][2:v][3:v]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0:shortest=1,format=yuv420p" \
      -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "$X264" -an "$R/page/pair-$an-vs-$bn.tmp.mp4" </dev/null \
      && mv "$R/page/pair-$an-vs-$bn.tmp.mp4" "$o" || { echo "pair1418: FAILED $o"; rc=1; continue; }; }
  echo "pair1418: $o done"
done
exit $rc
