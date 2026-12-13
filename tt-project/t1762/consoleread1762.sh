#!/bin/bash
# consoleread1762.sh: TT Console's cafe-prompt clips (console1762.py) at the equal encode (crf 23, the x264 line of
# post1762t.sh) and their still-area flicker on the clip's own still area (t1700/flicker1634c.py, key arm.on_own_mask;
# the stock clip of the same seed is only the measure's base clip). Run through fasth3-cpu. Resumes.
P=/home/smarton/fasth3/tt-metal/tt-project; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
S=/home/smarton/fasth3/private/flash-still; D=/home/smarton/fasth3/data/flash-still; E=$D/enc23; W=$S/rows/dt
C=$D/console-text/clips; L=$W/console.log
X264="-c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
mkdir -p $W $E
for s in 42 43; do
  n=ttc-lx-st1s-t-s$s; f=$C/$n/$n.mp4; st=t1762fl-served-st1s-n243-f6-t-s$s
  [ -s $f ] || { echo "no clip $n" >> $L; continue; }
  [ -s $E/$n-crf23.mp4 ] || ffmpeg -nostdin -v error -y -i $f -an $X264 $E/$n-crf23.tmp.mp4 >> $L 2>&1 && mv $E/$n-crf23.tmp.mp4 $E/$n-crf23.mp4
  [ -s $E/$st-crf23.mp4 ] || { echo "no stock crf 23 clip $st" >> $L; continue; }
  [ -s $W/flicker-console-s$s-crf23.json ] || $PY -I $P/t1700/flicker1634c.py $P/t1538 $W/flicker-console-s$s-crf23.json $E/$st-crf23.mp4 $E/$n-crf23.mp4 >> $L 2>&1 < /dev/null
  [ -s $W/flicker-console-s$s-export.json ] || $PY -I $P/t1700/flicker1634c.py $P/t1538 $W/flicker-console-s$s-export.json $D/out/t1762fl-served/$st.mp4 $f >> $L 2>&1 < /dev/null
done
echo "CONSOLEREAD DONE $(date -u +%H:%M:%S)" >> $L
