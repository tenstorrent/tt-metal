#!/bin/bash
# flflick1792.sh fl4|fl [deadline minutes] [now]  (task 1792; run detached) the first + last clips on one encode,
# like six1792.sh for text: waits for rows/<case>.made (the watcher writes it once the authors' reference is on
# yyz2-c21u08 and the per-forward rows exist; "now" skips that wait when the reference is already DONE there), then
# encodes the authors' fp32 frames and our device job's raw frames of the dense arm three ways (flick1792.sh enc),
# fetches, and reads them with flick3-1792.py: no codec loss, our export's encode, x264 crf 23, and crf 23 beside
# TT Console LightX2V's clip of the same pictures and seed (task 1762's, 10 s, 243 frames, x264 crf 23, no raw
# frames on record). Touches no render and no device. An encode waits at most LOCKWAIT s (300) on the box's cpu
# lock, then runs without it at nice 19 (updates 21:20 PST 12-13 and 03:28 PST 12-14); the copy takes no lock.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; TTP=$R/tt-project/harness/bin/ttp; A=yyz2-c21u08
D=/home/smarton/fasth3/data/flash-authors-ref; F=$D/bf16-flicker; O=$D/rows/bf16-flicker
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
CON=/home/smarton/fasth3/data/flash-still/console23/ttc-lx-ex4s-e-s42-crf23.mp4
C=${1:?fl4 or fl}; MAX=${2:-150}; NOW=${3:-}; LOCKWAIT=${LOCKWAIT:-300}
case $C in
fl4) REF=ref-fl-s42-f4; YUV=dev-out/fl4/run/frames/t1792fl-served-ex4s-n107-f4-e-s42-d3.yuv; ST=4 ;;
fl)  REF=ref-fl-s42;    YUV=dev-out/fl/run/frames/t1792fl-served-ex4s-n107-f6-e-s42-d5.yuv; ST=6 ;;
*) echo "usage: flflick1792.sh fl4|fl [deadline minutes] [now]"; exit 2 ;;
esac
now() { TZ=America/Los_Angeles date +'%H:%M:%S PST'; }
locked() {
  $TTP lock --cpu --timeout $LOCKWAIT $A -- "$@"; local rc=$?; [ $rc = 75 ] || return $rc
  echo "flflick $C $(now): the cpu lock of $A was busy for $LOCKWAIT s: without the lock, nice 19: $*"; "$@"
}
i=0
until [ -n "$NOW" ] || [ -e $D/rows/$C.made ]; do
  [ -e $D/rows/queue2.failed ] && [ $C = fl4 ] && { echo "flflick $C $(now): the second queue failed, no reference"; exit 3; }
  i=$((i + 1)); [ $i -le $MAX ] || { echo "flflick $C $(now): no rows/$C.made after $MAX min"; exit 4; }
  sleep 60
done
echo "flflick $C $(now): start (rows/$C.made: $(ls $D/rows/$C.made 2> /dev/null | wc -l))"
locked bash $X/flick1792.sh enc fp32$C $REF || { echo "flflick $C $(now): enc fp32$C failed"; exit 5; }
locked bash $X/flick1792.sh enc ours$C $YUV 1344x768 || { echo "flflick $C $(now): enc ours$C failed"; exit 6; }
bash $X/flick1792.sh fetch > /dev/null || { echo "flflick $C $(now): fetch failed"; exit 7; }
mkdir -p $O
run() { $R/tt-project/harness/bin/fasth3-cpu $PY -I $X/flick3-1792.py "$@"; }
for m in lossless:"no codec loss (x264 qp 0)" one-enc:"one encode (x264 ultrafast crf 20)" crf23:"x264 defaults crf 23"; do
  k=${m%%:*}
  run --clip "authors fp32=$F/fp32$C-$k.mp4" --clip "ours (device, dense)=$F/ours$C-$k.mp4" \
      --label "first + last, $ST steps, ${m#*:}" --out $O/$C-$k.json | tee $O/$C-$k.txt || exit 8
done
run --clip "authors fp32=$F/fp32$C-crf23.mp4" --clip "ours (device, dense)=$F/ours$C-crf23.mp4" \
    --clip "Console LightX2V (10 s clip)=$CON" \
    --label "first + last, $ST steps, x264 defaults crf 23, beside Console" --out $O/$C-console.json | tee $O/$C-console.txt || exit 9
echo "flflick $C $(now): tables read"
