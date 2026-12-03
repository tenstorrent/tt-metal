#!/bin/bash
# READY1236POST
# post1236.sh <label>: CPU only, after a blx04 job of task #1236. From the lossless frames in
# /home/smarton/fasth3/data/t1236/out/<label>: the served export of each clip (x264 veryfast crf 17, no sharpen; the
# encode is timed, then the clip's own sound is added with the video stream copied), the chat-run tools' numbers
# against the start picture (method.py, dark.py, first.py), the pair's look files (pair1236.py) and the rows
# (table1236.py), all under /home/smarton/fasth3/private/two-pass-erosmax/. Numbers only: the verdict words wait for
# the look at the videos, crops and stills. Run it as tt-project/harness/bin/fasth3-cpu bash post1236.sh <label>.
set -o pipefail
L=$1
case $L in v1t | v1tm025) ;; *) echo "bad label $L"; exit 2 ;; esac
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project/t1236; R=/home/smarton/fasth3/data/t1236; O=$R/out/$L
X=/home/smarton/fasth3/private/two-pass-erosmax; PY="$G/python_env/bin/python -I"; PIC=$R/frames/ex4-first.png
mkdir -p $X/clips $X/rows/work $X/pairs $X/crops $X/sheets
RAW="-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24"
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
clips=()
for j in $O/$L-ex4*.json; do
  [ -e "$j" ] || continue
  n=$(basename $j .json)
  [ -s $O/$n.yuv ] || { echo "$n: no frames"; continue; }
  if [ ! -s $X/clips/$n.mp4 ] || [ $O/$n.yuv -nt $X/clips/$n.mp4 ]; then
    t0=$(date +%s.%N)
    ffmpeg -v error -y -threads 4 $RAW -i $O/$n.yuv $ENC $X/clips/$n.v.tmp.mp4 || { echo "$n: export failed"; continue; }
    t1=$(date +%s.%N)
    echo "$n $(echo "$t1 - $t0" | bc -l | cut -c1-6) $(stat -c %s $X/clips/$n.v.tmp.mp4) load $(cut -d' ' -f1 /proc/loadavg)" >> $X/rows/encode-$L.txt
    if [ -s $O/$n.aud.npy ] && $PY - $O/$n.aud.npy $j $X/clips/$n.tmp.wav <<'PYWAV'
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
print("sound", pcm.shape, rate, round(pcm.shape[0] / rate, 3), "s", file=sys.stderr)
PYWAV
    then
      ffmpeg -v error -y -i $X/clips/$n.v.tmp.mp4 -i $X/clips/$n.tmp.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k $X/clips/$n.tmp.mp4 \
        && mv $X/clips/$n.tmp.mp4 $X/clips/$n.mp4 || { echo "$n: sound mux failed, video only"; mv $X/clips/$n.v.tmp.mp4 $X/clips/$n.mp4; }
    else
      echo "$n: no sound kept, video only"; mv $X/clips/$n.v.tmp.mp4 $X/clips/$n.mp4
    fi
    rm -f $X/clips/$n.v.tmp.mp4 $X/clips/$n.tmp.wav $X/clips/$n.tmp.mp4
  fi
  clips+=($X/clips/$n.mp4)
done
if [ ${#clips[@]} = 0 ]; then
  echo "task #1236 $L: no clip kept by the blx04 job ($(ls $O/*.error 2>/dev/null | wc -l) error files)"
  exit 1
fi
cd $X/rows/work || exit 2
$PY /home/smarton/chat-run/method.py $PIC $X/rows/method-$L.json "${clips[@]}" > $X/rows/method-$L.txt 2> $X/rows/method-$L.err
$PY /home/smarton/chat-run/dark.py $PIC "${clips[@]}" > $X/rows/dark-$L.txt 2> $X/rows/dark-$L.err
$PY /home/smarton/chat-run/first.py "${clips[@]}" > $X/rows/first-$L.txt 2> $X/rows/first-$L.err
$PY $P/pair1236.py $L > $X/rows/pair-$L.txt 2> $X/rows/pair-$L.err || echo "pair1236.py failed: $(tail -n 3 $X/rows/pair-$L.err)"
for a in f6 f4; do  # the optional one-pass clips at 6 and 4 forwards beside the two-pass clip, when kept
  [ -s $X/clips/$L-ex4s-10-$a-eu-s44.mp4 ] || continue
  $PY $P/pair1236.py $L-$a $L-ex4s-10-$a-eu-s44 $L-ex4s-10-f8-2p-s44 >> $X/rows/pair-$L.txt 2>> $X/rows/pair-$L.err || echo "pair1236.py $a failed"
done
$PY $P/table1236.py $L > $X/rows/table-$L.txt 2> $X/rows/table-$L.err || { echo "table1236.py failed: $(tail -n 3 $X/rows/table-$L.err)"; exit 3; }
cat $X/rows/pair-$L.txt $X/rows/table-$L.txt
