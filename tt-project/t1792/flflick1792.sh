#!/bin/bash
# flflick1792.sh fl4|fl [deadline minutes]  (task 1792; run detached) the first + last clips on one encode, like
# six1792.sh for text: waits for rows/<case>.made (the watcher writes it once the authors' reference is on
# yyz2-c21u08 and the per-forward rows exist), then encodes the authors' fp32 frames and our device job's raw frames
# of the dense arm three ways (flick1792.sh enc), fetches, and reads them with flick3-1792.py: no codec loss, our
# export's encode, x264 crf 23. No TT Console clip of this scene is on record. Touches no render and no device.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; TTP=$R/tt-project/harness/bin/ttp; A=yyz2-c21u08
D=/home/smarton/fasth3/data/flash-authors-ref; F=$D/bf16-flicker; O=$D/rows/bf16-flicker
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
C=${1:?fl4 or fl}; MAX=${2:-150}
case $C in
fl4) REF=ref-fl-s42-f4; YUV=dev-out/fl4/run/frames/t1792fl-served-ex4s-n107-f4-e-s42-d3.yuv; ST=4 ;;
fl)  REF=ref-fl-s42;    YUV=dev-out/fl/run/frames/t1792fl-served-ex4s-n107-f6-e-s42-d5.yuv; ST=6 ;;
*) echo "usage: flflick1792.sh fl4|fl [deadline minutes]"; exit 2 ;;
esac
now() { TZ=America/Los_Angeles date +'%H:%M:%S PST'; }
i=0
until [ -e $D/rows/$C.made ]; do
  [ -e $D/rows/queue2.failed ] && [ $C = fl4 ] && { echo "flflick $C $(now): the second queue failed, no reference"; exit 3; }
  i=$((i + 1)); [ $i -le $MAX ] || { echo "flflick $C $(now): no rows/$C.made after $MAX min"; exit 4; }
  sleep 60
done
echo "flflick $C $(now): rows/$C.made is there"
$TTP lock --cpu $A -- bash $X/flick1792.sh enc fp32$C $REF
$TTP lock --cpu $A -- bash $X/flick1792.sh enc ours$C $YUV 1344x768
$TTP lock --cpu $A -- bash $X/flick1792.sh fetch
run() { $R/tt-project/harness/bin/fasth3-cpu $PY -I $X/flick3-1792.py "$@"; }
for m in lossless:"no codec loss (x264 qp 0)" one-enc:"one encode (x264 ultrafast crf 20)" crf23:"x264 defaults crf 23"; do
  k=${m%%:*}
  run --clip "authors fp32=$F/fp32$C-$k.mp4" --clip "ours (device, dense)=$F/ours$C-$k.mp4" \
      --label "first + last, $ST steps, ${m#*:}" --out $O/$C-$k.json | tee $O/$C-$k.txt
done
echo "flflick $C $(now): tables read"
