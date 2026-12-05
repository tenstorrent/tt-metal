#!/usr/bin/env bash
# stills1320.sh: task #1320, CPU only: the stills an AI looks at. Run after stream1320.sh (it needs the exports).
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1320
E=/home/smarton/fasth3/data/t1320/export
O=/home/smarton/fasth3/private/erosmax-wobble-joins/stills
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
PY="/home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B"
V=/home/smarton/fasth3/data/t1236/out/v1t
SO=/home/smarton/fasth3/data/t1280/out/v1te/v1te-ex4fl-10-f4-eu-s44-c1.yuv
SN=/home/smarton/fasth3/data/t1316/out/srv/srv-ex4fl-10-f4-eu-s44.yuv
LX=/home/smarton/fasth3/data/t1299/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv
mkdir -p "$O"
rm -f "$T/stills.done"
fail() { echo "STILLS: failed at $1"; echo 3 > "$T/stills.done"; exit 0; }
$CPU $PY "$T/stills1320.py" frames "$O/stream-new" "$SN" 24 121 242 || fail frames-stream
$CPU $PY "$T/stills1320.py" frames "$O/start-e6" "$V/v1t-ex4s-10-f6-eu-s44.yuv" 24 121 242 || fail frames-e6
$CPU $PY "$T/stills1320.py" sheet "$O/sheet-stream-lossless.png" 118 8 "stream old join (job 553)=$SO" "stream new join (job 720)=$SN" || fail sheet-stream
$CPU $PY "$T/stills1320.py" sheet "$O/sheet-start-lossless.png" 118 8 "ErosMax one pass 6, old join (job 444..453)=$V/v1t-ex4s-10-f6-eu-s44.yuv" \
  "ErosMax two passes 8+3, old join=$V/v1t-ex4s-10-f8-2p-s44.yuv" "LightX2V 4, new join (job 707)=$LX" || fail sheet-start
$CPU $PY "$T/stills1320.py" sheet "$O/sheet-served.png" 118 8 "one pass 6 + sharpen, x264=$E/e6.sharp.mp4" "two passes, x264, no sharpen (f301/f302 web job)=$E/e2p.raw.mp4" \
  "stream old join + sharpen, x264=$E/so.sharp.mp4" "stream new join + sharpen, x264 (stream user)=$E/sn.sharp.mp4" || fail sheet-served
echo 0 > "$T/stills.done"
