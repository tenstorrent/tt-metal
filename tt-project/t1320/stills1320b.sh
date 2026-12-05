#!/usr/bin/env bash
# stills1320b.sh: task #1320, CPU only: the stills an AI looks at for the start-picture pair of blx04 job 737
# (old join against new join against the host float join, one pass 6 Euler forwards, same noise). Run after
# after1320.sh has made arm 6's host clips and exports.
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1320
E=/home/smarton/fasth3/data/t1320/export
N=/home/smarton/fasth3/data/t1320/out/v1t
O=/home/smarton/fasth3/private/erosmax-wobble-joins/stills
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
PY="/home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B"
V=/home/smarton/fasth3/data/t1236/out/v1t
A=v1t-ex4s-10-f6-eu-s44
rm -f "$T/stillsb.done"
fail() { echo "STILLSB: failed at $1"; echo 3 > "$T/stillsb.done"; exit 0; }
$CPU $PY "$T/stills1320.py" sheet "$O/sheet-start-pair-lossless.png" 118 8 "ErosMax one pass 6, OLD join (task 1236)=$V/$A.yuv" \
  "same noise, NEW join (blx04 job 737)=$N/$A.yuv" "same chunk decodes, FLOAT join on the host=$N/$A.hfloat.yuv" || fail sheet-pair
$CPU $PY "$T/stills1320.py" sheet "$O/sheet-start-pair-served.png" 118 8 "one pass 6 + sharpen, x264, OLD join=$E/e6.sharp.mp4" \
  "one pass 6 + sharpen, x264, NEW join=$E/n6.sharp.mp4" "one pass 6 + sharpen, x264, FLOAT join=$E/hf6.sharp.mp4" || fail sheet-served
echo 0 > "$T/stillsb.done"
