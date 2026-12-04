#!/bin/bash
# post8p3.sh <v1te|v1tm025> [export|rows|look|all|clean]: CPU only, after a pair job of task #1280 (the served two-pass
# start-picture recipe 8 small + 3 full, LCM as served against Euler; web-8plus3/RULE-8P3.txt). The served export of
# each clip the job kept (x264 veryfast crf 17, yuv420p, no sharpen, from the lossless frames, the clip's own sound) to
# web-8plus3/clips, the warm-up render to web-8plus3/warmup (dropped, not measured). Then k8p3.py: the rule's rows and
# verdict by numbers (on the lossless frames), the look files (crops, strips, pairs, difference videos), the table and
# the page. No seconds are read for the pair. clean: removes the lossless frames of clips whose export exists.
# Run it as tt-project/harness/bin/fasth3-cpu bash tt-project/t1280/post8p3.sh <label> [mode]
set -o pipefail
L=${1:?label}; what=${2:-all}
case $L in v1te|v1tm025) ;; *) echo "label $L: v1te or v1tm025"; exit 2 ;; esac
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project/t1280; R=/home/smarton/fasth3/data/t1280
O=$R/out/$L; X=/home/smarton/fasth3/private/stream-split/euler/web-8plus3; PY="$G/python_env/bin/python -I"
if [ "$what" = clean ]; then
  for y in $O/$L-ex*s-10-*.yuv; do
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
for j in $O/$L-ex*s-10-*.json; do
  [ -e "$j" ] || continue
  n=$(basename $j .json)
  case $n in *-w|*-w2|*-wr) D=$X/warmup ;; *) D=$X/clips ;; esac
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
[ $kept -gt 0 ] || { echo "task #1280 $L: no clip kept by the blx04 job ($(ls $O/*.error 2>/dev/null | wc -l) error files)"; exit 1; }
echo "POST8P3 $L exports: $(ls $X/clips/$L-*.mp4 2>/dev/null | wc -l) clips, $(ls $X/warmup/$L-*.mp4 2>/dev/null | wc -l) warm-up"
[ "$what" = export ] && exit 0
if [ "$what" = all ] || [ "$what" = rows ]; then
  $PY $P/k8p3.py rows $L > $X/rows/rows-$L.tmp 2> $X/rows/rows-$L.err || { echo "k8p3.py rows failed: $(tail -n 6 $X/rows/rows-$L.err)"; exit 3; }
  mv $X/rows/rows-$L.tmp $X/rows/rows-$L.txt
  cut -c1-330 $X/rows/rows-$L.txt
fi
if [ "$what" = all ] || [ "$what" = look ]; then
  $PY $P/k8p3.py look $L 2> $X/rows/look-$L.err || { echo "k8p3.py look failed: $(tail -n 6 $X/rows/look-$L.err)"; exit 4; }
fi
$PY $P/k8p3.py table && $PY $P/k8p3.py page || { echo "k8p3.py table/page failed"; exit 5; }
echo "POST8P3 $L done"
