#!/bin/bash
# post1260.sh: CPU only, after the blx04 job of task #1260 (label v1tc; tt-project/t1260/RULE-CHAIN.txt). The served
# stream export of each clip the job kept (x264 veryfast crf 17, yuv420p, no sharpen, from the lossless frames, the
# clip's own sound): the eight chain clips to stream-split/chain/clips with the start picture each one got, the
# warm-up renders to stream-split/chain/warmup (dropped, not measured). Then chat-run's first.py on the eight exports
# (the flicker numbers) and measure1260.py (the rule's rows, the table body and the look files).
# Numbers only: the look (J5) is read after it.
# Run it as tt-project/harness/bin/fasth3-cpu bash tt-project/t1260/post1260.sh [export|rows|look|all]
set -o pipefail
L=v1tc
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project/t1260; R=/home/smarton/fasth3/data/t1260
O=${T1260_O:-$R/out/$L}; X=${T1260_X:-/home/smarton/fasth3/private/stream-split/chain}; PY="$G/python_env/bin/python -I"
what=${1:-all}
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
    t0=$(date +%s.%N)
    ffmpeg -v error -y -threads 4 $RAW -i $O/$n.yuv $ENC $D/$n.v.tmp.mp4 || { echo "$n: export failed"; continue; }
    t1=$(date +%s.%N)
    echo "$n $(echo "$t1 - $t0" | bc -l | cut -c1-6) $(stat -c %s $D/$n.v.tmp.mp4) load $(cut -d' ' -f1 /proc/loadavg)" >> $X/rows/encode-$L.txt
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
[ $kept -gt 0 ] || { echo "task #1260 $L: no clip kept by the blx04 job ($(ls $O/*.error 2>/dev/null | wc -l) error files)"; exit 1; }
echo "POST1260 exports: $(ls $X/clips/*.mp4 2>/dev/null | wc -l) chain clips, $(ls $X/warmup/*.mp4 2>/dev/null | wc -l) warm-up"
[ "$what" = export ] && exit 0
if [ "$what" = all ] || [ "$what" = rows ]; then
  clips=$(for t in f4-eu f4r2-2p; do for k in 1 2 3 4; do [ -s $X/clips/$L-ex4fl-10-$t-s44-c$k.mp4 ] && echo $X/clips/$L-ex4fl-10-$t-s44-c$k.mp4; done; done)
  $PY /home/smarton/chat-run/first.py $clips > $X/rows/first-$L.txt 2> $X/rows/first-$L.err || echo "first.py failed: $(tail -n 2 $X/rows/first-$L.err)"
  sed 's/^/FIRST1260 /' $X/rows/first-$L.txt
  T1260_O=$O T1260_X=$X $PY $P/measure1260.py rows > $X/rows/rows-$L.txt 2> $X/rows/rows-$L.err || { echo "measure1260.py rows failed: $(tail -n 4 $X/rows/rows-$L.err)"; exit 3; }
  cat $X/rows/rows-$L.txt
fi
if [ "$what" = all ] || [ "$what" = look ]; then
  T1260_O=$O T1260_X=$X $PY $P/measure1260.py look 2> $X/rows/look-$L.err || { echo "measure1260.py look failed: $(tail -n 4 $X/rows/look-$L.err)"; exit 4; }
fi
echo "POST1260 done"
