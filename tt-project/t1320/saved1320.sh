#!/usr/bin/env bash
# saved1320.sh: task #1320, the saved-read cell (CPU only). Lossless ErosMax frames of the clip that task 1236 kept
# (old join, tree 51a4e808fa4c, blx04 jobs 444/445/453 of 12-03) and the LightX2V clips of the same picture and seed
# (job 366 old join, job 707 new join) are exported twice the way serving does (raw, and with its sharpen) and read
# by RULE-WOBBLE.txt. Run: nohup bash tt-project/t1320/saved1320.sh > <log> 2>&1 &
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1320
D=/home/smarton/fasth3/data/t1320
E=$D/export
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
PY="/home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B"
V=/home/smarton/fasth3/data/t1236/out/v1t
declare -A CLIP=(
  [e6]=$V/v1t-ex4s-10-f6-eu-s44.yuv [e4]=$V/v1t-ex4s-10-f4-eu-s44.yuv [e8]=$V/v1t-ex4s-10-f8-eu-s44.yuv
  [e2p]=$V/v1t-ex4s-10-f8-2p-s44.yuv
  [lxold]=/home/smarton/fasth3/data/t1205/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv
  [lx]=/home/smarton/fasth3/data/t1299/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv
)
mkdir -p "$E"
rm -f "$T/saved.done"
args=()
for n in e6 e4 e8 e2p lxold lx; do
  y=${CLIP[$n]}
  [ -s "$y" ] || { echo "SAVED: missing $y"; echo 3 > "$T/saved.done"; exit 0; }
  [ -s "$E/$n.raw.mp4" ] || $CPU $PY "$T/wobble1320.py" export "$y" "$E/$n.raw.mp4" || { echo 4 > "$T/saved.done"; exit 0; }
  [ -s "$E/$n.sharp.mp4" ] || $CPU $PY "$T/wobble1320.py" export "$y" "$E/$n.sharp.mp4" sharp || { echo 4 > "$T/saved.done"; exit 0; }
  args+=("$n=$y" "$n.raw=$E/$n.raw.mp4" "$n.sharp=$E/$n.sharp.mp4")
done
# the mp4 task 1236 measured (0.455) and its warm twin, as a check of the scale
P=/home/smarton/fasth3/private/two-pass-erosmax/clips
args+=("e6.t1236=$P/v1t-ex4s-10-f6-eu-s44.mp4" "e2p.t1236=$P/v1t-ex4s-10-f8-2p-s44.mp4")
for n in f6-eu f4-eu f8-eu f8-2p; do
  cmp -s "$V/v1t-ex4s-10-$n-s44.yuv" "$V/v1t-ex4s-10-$n-s44-w.yuv" && echo "SAVED: $n and its warm twin are equal byte for byte" \
    || echo "SAVED: $n and its warm twin differ"
done
rm -f "$T/rows-saved.json"
$CPU $PY "$T/wobble1320.py" read "$T/rows-saved.json" "${args[@]}" || { echo 5 > "$T/saved.done"; exit 0; }
$CPU $PY "$T/wobble1320.py" table "$T/rows-saved.json" lx > "$T/rows-saved.txt" || { echo 5 > "$T/saved.done"; exit 0; }
echo "SAVED: first.py on task 1236's mp4s:"
python3 -I /home/smarton/chat-run/first.py "$P/v1t-ex4s-10-f6-eu-s44.mp4" "$P/v1t-ex4s-10-f8-2p-s44.mp4" 2>&1 | cut -c1-400
echo 0 > "$T/saved.done"
