#!/bin/bash
# chain1330.sh: task #1330's CPU chain, one step at a time through fasth3-cpu (one process, 4 threads, nice 19,
# CPUs 16-23). No device, no tree code. A stopped chain goes on where it was: start it again.
#   ttp detach chain1330 --resumable -- tt-project/t1330/chain1330.sh
set -euo pipefail
ROOT=/home/smarton/fasth3/tt-metal/tt-project
CPU=$ROOT/harness/bin/fasth3-cpu
PY="/home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B"
OVL=$ROOT/t1330/ovl1330.py
WOB=$ROOT/t1320/wobble1320.py
DATA=/home/smarton/fasth3/data/t1330
OUT=/home/smarton/fasth3/private/erosmax-wobble-overlap
DEV=/home/smarton/fasth3/data/t1320/out/v1t/v1t-ex4s-10-f6-eu-s44.hfloat.yuv

step() { echo "$(date +%H:%M:%S) step: $*"; "$@"; }
say() { ttp note "$1" > /dev/null 2>&1 || true; }
row() { $CPU $PY -c 'import json,sys; d=json.load(open(sys.argv[1])); print("; ".join("overlap %s F %.3f A_step %.3f (stored Y %.3f, %.3f)" % (k[2:], d[k]["gray"]["F"], d[k]["gray"]["A_step"], d[k]["y"]["F"], d[k]["y"]["A_step"]) for k in ("ov2","ov3","ov4")))' "$1"; }

mkdir -p "$DATA" "$OUT"
step $CPU $PY $OVL time
step $CPU $PY $OVL dec text
step $CPU $PY $OVL interim text
say "t1330 chain: sign-text window decoded at the three overlaps (lossless, CPU): $(row $OUT/interim-text.json); leaves window next"
ttp obligation progress o497 "task 1330: sign-text window rows at chunk overlaps 2, 3 and 4 latent frames in $OUT/interim-text.json" > /dev/null 2>&1 || true
step $CPU $PY $OVL dec leaves
step $CPU $PY $OVL interim leaves
step $CPU $PY $OVL frames
pairs="dev=$DEV"
for k in 2 3 4; do
  pairs="$pairs ov$k=$DATA/ov$k.yuv"
done
for n in dev ov2 ov3 ov4; do
  src=$DATA/$n.yuv
  [ $n = dev ] && src=$DEV
  for e in x264 sharp; do
    out=$DATA/$n.$e.mp4
    if [ ! -s "$out" ]; then
      [ $e = sharp ] && step $CPU $PY $WOB export "$src" "$DATA/$n.$e.tmp.mp4" sharp
      [ $e = x264 ] && step $CPU $PY $WOB export "$src" "$DATA/$n.$e.tmp.mp4"
      mv "$DATA/$n.$e.tmp.mp4" "$out"
    fi
    pairs="$pairs $n.$e=$out"
  done
done
for scale in gray y; do
  rm -f "$OUT/rows-$scale.json"
  WOBBLE_SCALE=$scale step $CPU $PY $WOB read "$OUT/rows-$scale.json" $pairs
done
step $CPU $PY $OVL psnr
step $CPU $PY $OVL table
step $CPU $PY $OVL sheet
sha256sum "$WOB" "$OVL" "$OUT/RULE-OVERLAP.txt" > "$OUT/SHA256.txt"
say "t1330 chain: done; table in $OUT/TABLE.txt"
echo "$(date +%H:%M:%S) chain1330 done"
