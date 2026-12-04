#!/bin/bash
# posts1280.sh <ex4|ex2> [export|rows|bg|look|table|all|clean]: CPU only, after an arm S job of task #1280 (ErosMax
# stream chains, 4 small + 2 full with the Euler step against one pass 4 as served; RULE-EULER.txt). The served export
# of each clip the job kept (x264 veryfast crf 17, yuv420p, no sharpen, from the lossless frames, the clip's own sound)
# to euler/clips, the dropped warm-up renders to euler/warmup (not measured), each chain clip's start picture beside
# its export. Then ks1280.py: the rule's rows E1-E9 and the seconds per clip, the background-stability rows (tool of
# task 990: base as its reference side), the look files, the table and the page. VBench (E11) is a separate detached
# list: ks1280.py vblist, then harness/bin/fasth3-score --list. clean: removes the lossless frames of exported clips.
# Run it as tt-project/harness/bin/fasth3-cpu bash tt-project/t1280/posts1280.sh <case> [mode]
set -o pipefail
C=${1:?case}; what=${2:-all}; L=v1te
case $C in ex4|ex2) ;; *) echo "case $C: ex4 or ex2"; exit 2 ;; esac
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project/t1280; R=/home/smarton/fasth3/data/t1280
O=$R/out/$L; X=/home/smarton/fasth3/private/stream-split/euler; PY="$G/python_env/bin/python -I"
if [ "$what" = clean ]; then
  for y in $O/$L-${C}fl-10-*.yuv; do
    [ -e "$y" ] || continue
    n=$(basename $y .yuv)
    if [ -s $X/clips/$n.mp4 ] || [ -s $X/warmup/$n.mp4 ]; then rm -f $y && echo "$n: lossless frames removed"; else echo "$n: no export, frames kept"; fi
  done
  exit 0
fi
mkdir -p $X/clips $X/warmup $X/rows/bg $X/rows/vb $X/pairs $X/crops
RAW="-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24"
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
kept=0
for j in $O/$L-${C}fl-10-*.json; do
  [ -e "$j" ] || continue
  n=$(basename $j .json)
  case $n in *-w|*-w2|*-wr) D=$X/warmup ;; *) D=$X/clips ;; esac
  [ -s $O/$n.start.png ] && { [ -s $D/$n.start.png ] || cp $O/$n.start.png $D/$n.start.png; }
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
[ $kept -gt 0 ] || { echo "task #1280 arm S $C: no clip kept by the blx04 job ($(ls $O/*.error 2>/dev/null | wc -l) error files)"; exit 1; }
echo "POSTS1280 $C exports: $(ls $X/clips/$L-${C}fl-*.mp4 2>/dev/null | wc -l) clips, $(ls $X/warmup/$L-${C}fl-*.mp4 2>/dev/null | wc -l) warm-up"
[ "$what" = export ] && exit 0
if [ "$what" = all ] || [ "$what" = rows ]; then
  $PY $P/ks1280.py rows $C > $X/rows/rows-s-$C.tmp 2> $X/rows/rows-s-$C.err || { echo "ks1280.py rows failed: $(tail -n 6 $X/rows/rows-s-$C.err)"; exit 3; }
  mv $X/rows/rows-s-$C.tmp $X/rows/rows-s-$C.txt
  echo "POSTS1280 $C rows: $(wc -l < $X/rows/rows-s-$C.txt) lines in $X/rows/rows-s-$C.txt"
fi
if [ "$what" = all ] || [ "$what" = bg ]; then
  $PY $P/ks1280.py bgpairs $C || { echo "ks1280.py bgpairs failed"; exit 6; }
  $PY $G/tt-project/t990/bgstab.py --pairs $X/rows/bg/pairs-$C.txt --out $X/rows/bg/rows-$C.jsonl --viz $X/rows/bg/viz-$C --cell s-$C \
    > $X/rows/bg/bgstab-$C.log 2>&1 || echo "bgstab.py failed on $C: $(tail -n 4 $X/rows/bg/bgstab-$C.log | cut -c1-300)"
  echo "POSTS1280 $C background rows: $(wc -l < $X/rows/bg/rows-$C.jsonl 2>/dev/null || echo 0) of $(wc -l < $X/rows/bg/pairs-$C.txt)"
fi
if [ "$what" = all ] || [ "$what" = look ]; then
  $PY $P/ks1280.py look $C 2> $X/rows/look-s-$C.err || { echo "ks1280.py look failed: $(tail -n 6 $X/rows/look-s-$C.err)"; exit 4; }
fi
$PY $P/ks1280.py table && $PY $P/ks1280.py page || { echo "ks1280.py table/page failed"; exit 5; }
echo "POSTS1280 $C done"
