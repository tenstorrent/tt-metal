#!/usr/bin/env bash
# stream1320.sh: task #1320, CPU only (RULE-WOBBLE.txt, addition of 03:57 PST 12-05, points 8 and 9).
# (1) the ErosMax stream-shape pair from the same latents (latent sha256 aaceb484c11d1c71): old join (task 1280,
#     blx04 job 553, tree 51a4e808fa4c) against new join (task 1316, blx04 job 720, tree 1f60777b73a1), frame by frame;
# (2) both exported raw and with serving's sharpen; (3) rows on both scales; (4) LightX2V's first 73 frames joined
#     on CPU the old way, the new way and in float (tasks 1254 and 1299), the same; (5) sha256 of every file read.
# Run: nohup bash tt-project/t1320/stream1320.sh > <log> 2>&1 &
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1320
D=/home/smarton/fasth3/data/t1320
E=$D/export
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
PYBIN=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
PY="$PYBIN -I -B"
declare -A CLIP=(
  [so]=/home/smarton/fasth3/data/t1280/out/v1te/v1te-ex4fl-10-f4-eu-s44-c1.yuv
  [sn]=/home/smarton/fasth3/data/t1316/out/srv/srv-ex4fl-10-f4-eu-s44.yuv
  [snb]=/home/smarton/fasth3/data/t1316/out/srv/srv-ex4fl-10-f4-eu-s44-b.yuv
  [l73o]=/home/smarton/fasth3/data/t1254/L/join.yuv
  [l73n]=/home/smarton/fasth3/data/t1299/L/join-new.yuv
  [l73f]=/home/smarton/fasth3/data/t1254/L/cpu.yuv
)
mkdir -p "$E"
rm -f "$T/stream.done"
fail() { echo "STREAM: failed at $1"; echo "$2" > "$T/stream.done"; exit 0; }
{
  $CPU $PY "$T/cmp1320.py" "${CLIP[so]}" "${CLIP[sn]}" "$T/cmp-stream.json" || fail cmp 3
  $CPU $PY "$T/cmp1320.py" "${CLIP[sn]}" "${CLIP[snb]}" || fail cmp-repeat 3
  $CPU $PY "$T/cmp1320.py" "${CLIP[l73o]}" "${CLIP[l73n]}" "$T/cmp-l73.json" || fail cmp-l73 3
  $CPU $PY "$T/cmp1320.py" "${CLIP[l73f]}" "${CLIP[l73n]}" "$T/cmp-l73-float.json" || fail cmp-l73f 3
} > "$T/cmp-stream.txt" 2>&1
grep -E 'CLEAN' "$T/cmp-stream.txt"
for n in so sn l73o l73n l73f; do
  [ -s "$E/$n.raw.mp4" ] || $CPU $PY "$T/wobble1320.py" export "${CLIP[$n]}" "$E/$n.raw.mp4" || fail export 4
  [ -s "$E/$n.sharp.mp4" ] || $CPU $PY "$T/wobble1320.py" export "${CLIP[$n]}" "$E/$n.sharp.mp4" sharp || fail export 4
done
sargs=(); largs=()
for n in so sn; do sargs+=("$n=${CLIP[$n]}" "$n.raw=$E/$n.raw.mp4" "$n.sharp=$E/$n.sharp.mp4"); done
for n in l73o l73n l73f; do largs+=("$n=${CLIP[$n]}" "$n.raw=$E/$n.raw.mp4" "$n.sharp=$E/$n.sharp.mp4"); done
for s in gray y; do
  suf=""; [ $s = y ] && suf=-y
  out=$T/rows-stream$suf.json
  rm -f "$out.tmp"
  WOBBLE_SCALE=$s $CPU $PY "$T/wobble1320.py" read "$out.tmp" "${sargs[@]}" || fail "read stream $s" 5
  mv "$out.tmp" "$out"
  $CPU $PY "$T/wobble1320.py" table "$out" sn > "${out%.json}.txt" || fail "table stream $s" 5
  out=$T/rows-l73$suf.json
  rm -f "$out.tmp"
  WOBBLE_SCALE=$s $CPU $PY "$T/wobble1320.py" read "$out.tmp" "${largs[@]}" || fail "read l73 $s" 5
  mv "$out.tmp" "$out"
  $CPU $PY "$T/wobble1320.py" table "$out" l73f > "${out%.json}.txt" || fail "table l73 $s" 5
done
{
  sha256sum "$T/wobble1320.py" "$T/cmp1320.py" "${CLIP[snb]}"
  for a in "${sargs[@]}" "${largs[@]}"; do sha256sum "${a#*=}"; done
} > "$T/clips-stream.sha256" || fail sha 6
echo 0 > "$T/stream.done"
