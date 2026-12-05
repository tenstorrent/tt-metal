#!/usr/bin/env bash
# scale1320.sh: task #1320, CPU only, after saved1320.sh. (1) how ffmpeg's grey decode (first.py's) maps the stored Y
# plane; (2) the judged clip and the two-pass clip exported with task 1236's x264 arguments (no bframes=0, no mbtree=0)
# and with one of serving's two switches at a time; (3) every clip read twice, on first.py's scale and on the stored Y
# plane; (4) sha256 of every file read; (5) first.py's own line. Run: nohup bash tt-project/t1320/scale1320.sh > <log> 2>&1 &
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1320
D=/home/smarton/fasth3/data/t1320
E=$D/export
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
PYBIN=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
PY="$PYBIN -I -B"
V=/home/smarton/fasth3/data/t1236/out/v1t
P=/home/smarton/fasth3/private/two-pass-erosmax/clips
BASE=colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv
declare -A CLIP=(
  [e6]=$V/v1t-ex4s-10-f6-eu-s44.yuv [e4]=$V/v1t-ex4s-10-f4-eu-s44.yuv [e8]=$V/v1t-ex4s-10-f8-eu-s44.yuv
  [e2p]=$V/v1t-ex4s-10-f8-2p-s44.yuv
  [lxold]=/home/smarton/fasth3/data/t1205/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv
  [lx]=/home/smarton/fasth3/data/t1299/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv
)
rm -f "$T/scale.done"
fail() { echo "SCALE: failed at $1"; echo "$2" > "$T/scale.done"; exit 0; }
$CPU $PY "$T/wobble1320.py" scale "${CLIP[e6]}" || fail scale-yuv 3
$CPU $PY "$T/wobble1320.py" scale "$E/e6.raw.mp4" || fail scale-mp4 3
$CPU $PY "$T/wobble1320.py" scale "$P/v1t-ex4s-10-f6-eu-s44.mp4" || fail scale-t1236 3
args=()
for n in e6 e4 e8 e2p lxold lx; do
  args+=("$n=${CLIP[$n]}" "$n.raw=$E/$n.raw.mp4" "$n.sharp=$E/$n.sharp.mp4")
done
for n in e6 e2p lx; do
  [ -s "$E/$n.x1236.mp4" ] || $CPU $PY "$T/wobble1320.py" export "${CLIP[$n]}" "$E/$n.x1236.mp4" "$BASE" || fail export 4
  [ -s "$E/$n.mbtree0.mp4" ] || $CPU $PY "$T/wobble1320.py" export "${CLIP[$n]}" "$E/$n.mbtree0.mp4" "$BASE:mbtree=0" || fail export 4
  [ -s "$E/$n.bframes0.mp4" ] || $CPU $PY "$T/wobble1320.py" export "${CLIP[$n]}" "$E/$n.bframes0.mp4" "$BASE:bframes=0" || fail export 4
  args+=("$n.x1236=$E/$n.x1236.mp4" "$n.mbtree0=$E/$n.mbtree0.mp4" "$n.bframes0=$E/$n.bframes0.mp4")
done
args+=("e6.t1236=$P/v1t-ex4s-10-f6-eu-s44.mp4" "e2p.t1236=$P/v1t-ex4s-10-f8-2p-s44.mp4")
for s in gray y; do
  out=$T/rows-saved.json; [ $s = y ] && out=$T/rows-saved-y.json
  rm -f "$out.tmp"
  WOBBLE_SCALE=$s $CPU $PY "$T/wobble1320.py" read "$out.tmp" "${args[@]}" || fail "read $s" 5
  mv "$out.tmp" "$out"
  $CPU $PY "$T/wobble1320.py" table "$out" lx > "${out%.json}.txt" || fail "table $s" 5
done
{
  sha256sum "$T/wobble1320.py" /home/smarton/chat-run/first.py
  for a in "${args[@]}"; do sha256sum "${a#*=}"; done
} > "$T/clips.sha256" || fail sha 6
echo "SCALE: first.py's own lines (its -pix_fmt gray decode):"
$CPU $PY /home/smarton/chat-run/first.py "$P/v1t-ex4s-10-f6-eu-s44.mp4" "$P/v1t-ex4s-10-f8-2p-s44.mp4" "$E/e6.raw.mp4" "$E/e6.sharp.mp4" \
  "$E/e4.sharp.mp4" "$E/e2p.raw.mp4" 2>&1 | cut -c1-400
echo 0 > "$T/scale.done"
