#!/bin/bash
# fine1762g.sh: crf 23 re-encodes of the three as-served HyperFlow 8 first+last clips on record (task 1712, no new
# render), then the two fixed windows with four decimals for stock, T2, T3, Console and HyperFlow 8 (fine1762g.py).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; E=/home/smarton/fasth3/data/flash-still/enc23; W=/home/smarton/fasth3/private/flash-still/rows/dg
H=/home/smarton/fasth3/data/t1712/outC/t1712hf-served; C=/home/smarton/fasth3/data/flash-still/console23
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
X264="-c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
a=()
for s in 42 43 44; do
  b=t1712hf-served-hex4s-n243-f8-e-s$s
  [ -s $E/$b-crf23.mp4 ] || { ffmpeg -nostdin -v error -y -threads 4 -i $H/$b.mp4 $X264 -an $E/$b-crf23.tmp.mp4 && mv $E/$b-crf23.tmp.mp4 $E/$b-crf23.mp4; }
  w=df; [ $s = 42 ] && w=dt
  a+=("ex4s-n243-f6-e-s$s-d5=$E/t1762dg-served-ex4s-n243-f6-e-s$s-d5-crf23.mp4" "ex4s-n243-f6-e-s$s-d2=$E/t1762$w-served-ex4s-n243-f6-e-s$s-d2-crf23.mp4" "ex4s-n243-f6-e-s$s-d3=$E/t1762dg-served-ex4s-n243-f6-e-s$s-d3-crf23.mp4" "console-s$s=$C/ttc-lx-ex4s-e-s$s-crf23.mp4" "hf8-s$s=$E/$b-crf23.mp4" "hf8-export-s$s=$H/$b.mp4")
done
$PY -I $P/t1762/fine1762g.py $W/fine.tmp.json "${a[@]}" > $W/fine.log 2>&1 && mv $W/fine.tmp.json $W/fine.json
echo "FINE1762G DONE rc $?" >> $W/fine.log
