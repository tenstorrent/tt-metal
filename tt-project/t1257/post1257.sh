#!/bin/bash
# t1257: the one comparison's exports and measures, CPU only, after the main-arm job has written its clip.
# Run: tt-project/harness/bin/fasth3-cpu bash tt-project/t1257/post1257.sh
# 1. the served encode of each clip from its lossless 1344x768 yuv420p frames (sulphur ltx_server/h3.py X264_ARGS:
#    x264 veryfast crf 17, 24 fps, no filter, no sharpen); 2. a half-size pair (ours left, main right) and a sheet of
#    frames 0, 40, 79, 120, 157 (ours top, main bottom) for the look; 3. post1257.py: the rows by RULE.txt -> TABLE.txt.
# Writes only under /home/smarton/fasth3/data/t1257/out/cmp. Prints short lines only. No time figures.
set -u
D=/home/smarton/fasth3/tt-metal/tt-project/t1257
O=${T1257_O:-/home/smarton/fasth3/data/t1257/out}
X=$O/cmp
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
OURS=/home/smarton/fasth3/data/t1227/out/lxd/lxd-fp-d-s44.yuv
MAIN=$O/main-fp-d/main-fp-d-s44.yuv
RAW="-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24"
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
SEL="select='eq(n\,0)+eq(n\,40)+eq(n\,79)+eq(n\,120)+eq(n\,157)',scale=448:256,tile=5x1"
mkdir -p $X
if [ ! -s $MAIN ] || [ ! -s $O/main-fp-d/main-fp-d-s44.json ]; then
  echo "POST1257: no main clip at $MAIN: the job did not finish its clip" | tee $X/NOCLIP.txt
  tail -n 3 $O/main-fp-d/batch/run.log 2>/dev/null | cut -c1-300 | tee -a $X/NOCLIP.txt
  exit 3
fi
for p in ours:$OURS main:$MAIN; do
  n=${p%%:*}; y=${p#*:}
  [ "$(stat -L -c %s $y)" = 244629504 ] || { echo "POST1257: $n frames file is not 158 x 1344x768 yuv420p" | tee $X/NOCLIP.txt; exit 4; }
  if [ ! -s $X/$n-crf17.mp4 ]; then
    ffmpeg -v error -y -threads 4 $RAW -i $y $ENC $X/$n-crf17.tmp.mp4 && mv $X/$n-crf17.tmp.mp4 $X/$n-crf17.mp4 \
      || { echo "POST1257: export of $n failed"; exit 5; }
  fi
done
[ -s $X/pair.mp4 ] || { ffmpeg -v error -y -threads 4 $RAW -i $OURS $RAW -i $MAIN -filter_complex \
  "[0:v]scale=672:384[a];[1:v]scale=672:384[b];[a][b]hstack" $ENC $X/pair.tmp.mp4 && mv $X/pair.tmp.mp4 $X/pair.mp4; } \
  || echo "POST1257: pair clip failed (look only)"
[ -s $X/sheet.png ] || ffmpeg -v error -y -threads 4 -i $X/ours-crf17.mp4 -i $X/main-crf17.mp4 -filter_complex \
  "[0:v]$SEL[a];[1:v]$SEL[b];[a][b]vstack" -frames:v 1 -update 1 $X/sheet.png || echo "POST1257: sheet failed (look only)"
$PY $D/post1257.py $X $O/main-fp-d/main-fp-d-s44.json $O/main-fp-d/setup.jsonl || { echo "POST1257: measures failed"; exit 6; }
echo "POST1257: done, table at $X/TABLE.txt"
