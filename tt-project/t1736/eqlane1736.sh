#!/bin/bash
# eqlane1736.sh <arm> ...: runs ON the lane box yyz2-d35u02 (message id 5201, 02:12 PST 12-13): the equal-encode pass of
# the first+last sweep arms, moved off the project host. Per clip (stock once, then each arm, seeds 42-44): the raw
# export (crf 17) is re-encoded with the x264 line of eq1736.sh at crf 23 by the ffmpeg of this folder, then method.py
# (static_text, static_leaves) and pulse1432.py (still amp) read the crf 23 clip. Up to 4 clips at once, nice 19, idle
# io class, on cores $EQLANE_CORES (48-63: 0-47 stay free for a device job). While run/EQLANE-PAUSE exists no new clip
# starts. Out: data/post/eq23/{clips,method,pulse}/. Resumes. Markers: EQLANE_START, EQLANE_CLIP <name> rc, EQLANE_END bad=.
set -u
RD=/mnt/raid/smarton/fasth3-d35u02/t1736; export P=$RD/data/post E=$RD/data/post/eq23 TL=$RD/tools
export PY=/mnt/raid/smarton/fasth3-d35u02/venv/bin/python PATH=$RD/ffmpeg/bin:$PATH C=ex4s-n243-fx-e
export CORES=${EQLANE_CORES:-48-63} PAUSE=$RD/run/EQLANE-PAUSE
export X264="-c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') eqlane: $*"; }; export -f say
mkdir -p $E/clips $E/method $E/pulse $E/tmp
one() {   # <pair arm> <clip label> <seed>
    local src=$P/fl1736-$1-vs-fl1736-stock/clips/fl1736-$2-$C-s$3-raw.mp4 n=fl1736-$2-$C-s$3 c r=0 run="nice -n 19 ionice -c 3 taskset -c $CORES"
    c=$E/clips/$n-crf23.mp4
    while [ -e "$PAUSE" ]; do sleep 5; done
    if [ ! -s "$src" ]; then say "EQLANE_CLIP $n rc=3 MISSING $src"; return 1; fi
    [ -s "$c" ] || { $run ffmpeg -v error -y -threads 4 -i "$src" $X264 -an "$E/tmp/$n.mp4" && mv "$E/tmp/$n.mp4" "$c"; } || r=4
    [ $r -ne 0 ] || [ -s "$E/method/$n.json" ] || { $run "$PY" -I "$TL/chat-run/method.py" "$TL/chat-run/chili/ex4-first.jpg" "$E/tmp/$n.json" "$c" > "$E/tmp/$n.method.out" 2>&1 && mv "$E/tmp/$n.json" "$E/method/$n.json"; } || r=5
    echo "$n|HyperFlow Flash $2|6|$c" > "$E/tmp/$n.list"
    [ $r -ne 0 ] || [ -s "$E/pulse/$n.jsonl" ] || { $run "$PY" -I "$TL/t1438/pulse1432.py" read "$E/tmp/$n.jsonl" "$E/tmp/$n.list" > "$E/tmp/$n.pulse.out" 2>&1 && mv "$E/tmp/$n.jsonl" "$E/pulse/$n.jsonl"; } || r=6
    say "EQLANE_CLIP $n rc=$r load $(cut -d' ' -f1 /proc/loadavg)"; return $r
}
export -f one
say "EQLANE_START $* cores $CORES load $(cut -d' ' -f1 /proc/loadavg) $(ffmpeg -version 2>&1 | head -n 1 | cut -c1-45)"
{ for s in 42 43 44; do echo "$1 stock $s"; done; for a in "$@"; do for s in 42 43 44; do echo "$a $a $s"; done; done; } \
    | xargs -P 4 -L 1 bash -c 'one "$@"' _
rc=$?
(cd $E/clips && sha256sum *-crf23.mp4 > $E/SHA256-clips.txt)
say "EQLANE_END bad=$rc: $(ls $E/pulse | grep -c jsonl) pulse files, load $(cut -d' ' -f1 /proc/loadavg)"; exit $rc
