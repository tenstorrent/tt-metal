#!/bin/bash
# READY1252POST
# post1252.sh <label>: CPU only, after a blx04 job of task #1252. From the lossless frames in
# /home/smarton/fasth3/data/t1252/out/<label>: the served export of each read clip (x264 veryfast crf 17, no sharpen,
# the clip's own sound added with the video stream copied; warm-up clips are not exported), the chat-run tool's
# numbers against the start picture for the start-picture clip and for task 1236's head two-pass clip (method.py),
# and this task's rows and look files (measure1252.py), all under /home/smarton/fasth3/private/two-pass-recipe/.
# No time is read or written. Numbers only: the pass or miss words come from RULE-CONFIRM.txt after the look.
# Run it as tt-project/harness/bin/fasth3-cpu bash post1252.sh <label>.
set -o pipefail
L=$1
case $L in v1t | v1tm025) ;; *) echo "bad label $L"; exit 2 ;; esac
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project/t1252; R=/home/smarton/fasth3/data/t1252; O=$R/out/$L
X=/home/smarton/fasth3/private/two-pass-recipe; PY="$G/python_env/bin/python -I"
PIC=/home/smarton/fasth3/data/t1236/frames/ex4-first.png
HEADCLIP=/home/smarton/fasth3/private/two-pass-erosmax/clips/$L-ex4s-10-f8-2p-s44.mp4
mkdir -p $X/clips $X/rows/work
RAW="-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24"
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
n_ok=0
for j in $O/$L-ex4*.json; do
  [ -e "$j" ] || continue
  n=$(basename $j .json)
  case $n in *-w) continue ;; esac
  [ -s $O/$n.yuv ] || { echo "$n: no frames"; continue; }
  if [ ! -s $X/clips/$n.mp4 ] || [ $O/$n.yuv -nt $X/clips/$n.mp4 ]; then
    ffmpeg -v error -y -threads 4 $RAW -i $O/$n.yuv $ENC $X/clips/$n.v.tmp.mp4 || { echo "$n: export failed"; continue; }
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
print("sound", pcm.shape, rate, file=sys.stderr)
PYWAV
    then
      ffmpeg -v error -y -i $X/clips/$n.v.tmp.mp4 -i $X/clips/$n.tmp.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k $X/clips/$n.tmp.mp4 \
        && mv $X/clips/$n.tmp.mp4 $X/clips/$n.mp4 || { echo "$n: sound mux failed, video only"; mv $X/clips/$n.v.tmp.mp4 $X/clips/$n.mp4; }
    else
      echo "$n: no sound kept, video only"; mv $X/clips/$n.v.tmp.mp4 $X/clips/$n.mp4
    fi
    rm -f $X/clips/$n.v.tmp.mp4 $X/clips/$n.tmp.wav $X/clips/$n.tmp.mp4
  fi
  n_ok=$((n_ok + 1))
  echo "$n: exported $(stat -c %s $X/clips/$n.mp4) bytes, $(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 $X/clips/$n.mp4) frames"
done
if [ $n_ok = 0 ]; then
  echo "task #1252 $L: no read clip kept by the blx04 job ($(ls $O/*.error 2>/dev/null | wc -l) error files)"
  exit 1
fi
cd $X/rows/work || exit 2
S=$X/clips/$L-ex4s-10-f8-2p-s44.mp4
if [ -s $S ]; then
  $PY /home/smarton/chat-run/method.py $PIC $X/rows/method-$L.json $S $HEADCLIP > $X/rows/method-$L.txt 2> $X/rows/method-$L.err \
    || echo "method.py failed: $(tail -n 3 $X/rows/method-$L.err)"
fi
$PY $P/measure1252.py $L > $X/rows/measure-$L.txt 2> $X/rows/measure-$L.err || { echo "measure1252.py failed: $(tail -n 5 $X/rows/measure-$L.err)"; exit 3; }
cat $X/rows/measure-$L.txt
