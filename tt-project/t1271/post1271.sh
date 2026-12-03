#!/bin/bash
# post1271.sh: CPU only, after the blx04 job of task #1271 (label v1td; tt-project/t1271/RULE-DIP.txt (4)). The served
# stream export of each clip the job kept (x264 veryfast crf 17, yuv420p, no sharpen, from the lossless frames, the
# clip's own sound): the four chain clips (4 small + 2 full as it is, and with the Euler step; c1 and c2) to
# stream-split/dip/k/clips with the start picture each one got, the warm-up renders to dip/k/warmup (dropped, not
# measured). Then k1271.py: the rule's rows and verdict by numbers, and the look files (pairs, crops).
# No seconds are read (the optimization pause holds). clean: removes the lossless frames of clips whose export exists.
# Run it as tt-project/harness/bin/fasth3-cpu bash tt-project/t1271/post1271.sh [export|rows|look|all|clean]
set -o pipefail
L=v1td
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project/t1271; R=/home/smarton/fasth3/data/t1271
O=$R/out/$L; X=/home/smarton/fasth3/private/stream-split/dip/k; PY="$G/python_env/bin/python -I"
what=${1:-all}
if [ "$what" = clean ]; then
  for y in $O/$L-ex4fl-10-*.yuv; do
    [ -e "$y" ] || continue
    n=$(basename $y .yuv)
    if [ -s $X/clips/$n.mp4 ] || [ -s $X/warmup/$n.mp4 ]; then rm -f $y && echo "$n: lossless frames removed"; else echo "$n: no export, frames kept"; fi
  done
  exit 0
fi
mkdir -p $X/clips $X/warmup $X/rows $X/pairs $X/crops
RAW="-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24"
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
kept=0
for j in $O/$L-ex4fl-10-*.json; do
  [ -e "$j" ] || continue
  n=$(basename $j .json)
  case $n in *-w|*-w2|*-wr) D=$X/warmup ;; *) D=$X/clips ;; esac
  [ -s $O/$n.start.png ] && [ ! -s $D/$n.start.png ] && cp $O/$n.start.png $D/$n.start.png
  [ -s $O/$n.yuv ] || { [ -s $D/$n.mp4 ] && kept=$((kept + 1)) || echo "$n: no frames"; continue; }
  if [ ! -s $D/$n.mp4 ] || [ $O/$n.yuv -nt $D/$n.mp4 ]; then
    ffmpeg -v error -y -threads 4 $RAW -i $O/$n.yuv $ENC $D/$n.v.tmp.mp4 || { echo "$n: export failed"; continue; }
    if [ -s $O/$n.aud.npy ] && $PY - $O/$n.aud.npy $j $D/$n.tmp.wav <<'PYWAV'
import json, sys, wave
import numpy as np
a = np.load(sys.argv[1]).astype(np.float32)
rate = int(json.load(open(sys.argv[2])).get("sampling_rate") or 0)
assert rate > 0 and a.size > 0
if a.ndim == 2 and a.shape[0] <= 8 and a.shape[0] < a.shape[1]:
    a = a.T  # channels first -> frames x channels
a = a.reshape(a.shape[0], -1)
pcm = (np.clip(a, -1.0, 1.0) * 32767.0).astype("<i2")
with wave.open(sys.argv[3], "wb") as w:
    w.setnchannels(pcm.shape[1]); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm.tobytes())
PYWAV
    then
      ffmpeg -v error -y -i $D/$n.v.tmp.mp4 -i $D/$n.tmp.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k $D/$n.tmp.mp4 \
        && mv $D/$n.tmp.mp4 $D/$n.mp4 || { echo "$n: sound mux failed, video only"; mv $D/$n.v.tmp.mp4 $D/$n.mp4; }
    else
      echo "$n: no sound kept, video only"; mv $D/$n.v.tmp.mp4 $D/$n.mp4
    fi
    rm -f $D/$n.v.tmp.mp4 $D/$n.tmp.wav $D/$n.tmp.mp4
  fi
  kept=$((kept + 1))
done
[ $kept -gt 0 ] || { echo "task #1271 $L: no clip kept by the blx04 job ($(ls $O/*.error 2>/dev/null | wc -l) error files)"; exit 1; }
echo "POST1271 exports: $(ls $X/clips/*.mp4 2>/dev/null | wc -l) chain clips, $(ls $X/warmup/*.mp4 2>/dev/null | wc -l) warm-up"
[ "$what" = export ] && exit 0
if [ "$what" = all ] || [ "$what" = rows ]; then
  $PY $P/k1271.py rows > $X/rows/rows-$L.txt 2> $X/rows/rows-$L.err || { echo "k1271.py rows failed: $(tail -n 4 $X/rows/rows-$L.err)"; exit 3; }
  cut -c1-400 $X/rows/rows-$L.txt
fi
if [ "$what" = all ] || [ "$what" = look ]; then
  $PY $P/k1271.py look 2> $X/rows/look-$L.err || { echo "k1271.py look failed: $(tail -n 4 $X/rows/look-$L.err)"; exit 4; }
fi
echo "POST1271 done"
