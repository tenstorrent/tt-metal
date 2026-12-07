#!/bin/bash
# Task #1445: read task 1456's port clips instead of rendering the same cells twice (coordinator update 14:25 PST 12-07).
# Reflink copies of the finished row clips of its job (out/flashs<k> and out/flasho<k> under /home/smarton/fasth3/data/t1444,
# read only) into this task's own out/flashs56 and out/flasho56, under the names the post step reads (flashS-<token>,
# flashO-<token>). A clip already copied is kept; its record says where it came from (the seconds in it are task 1456's
# job, not this task's). One line per clip; exit 0 also when nothing is there yet.
# Only clips whose record names the head that is to land (WANT) are taken.
#   adopt1445.sh            K=<k> (default 2)   SRC=<task 1456's out folder>
WANT=${PORT_SHA:-10155687b2b4344e0a38b5d90be9de33b0a08162}
SRC=${SRC:-/home/smarton/fasth3/data/t1444/out}; R=/home/smarton/fasth3/data/t1445; K=${K:-2}
FS=$((1344 * 768 * 3 / 2))
for arm in s o; do
    L=$SRC/flash$arm$K; U=$(echo $arm | tr so SO); O=$R/out/flash${arm}56
    [ -d "$L" ] || { echo "adopt: no $L yet"; continue; }
    for rec in "$L"/flash$arm$K-*.json; do
        [ -s "$rec" ] || continue
        n=$(basename "$rec" .json); tok=${n#flash$arm$K-}
        case $tok in w*) continue ;; esac
        m=flash$U-$tok
        [ -s "$O/$m.json" ] && continue
        grep -q "\"tree\": \"$WANT\"" "$rec" || { echo "adopt: $n is not on ${WANT:0:12}: left"; continue; }
        y=$L/frames/$n.yuv; nf=${tok#*-n}; nf=${nf%%-*}
        [ -s "$y" ] && [ "$(stat -c %s "$y")" = $((nf * FS)) ] || { echo "adopt: no whole frames for $n"; continue; }
        mkdir -p "$O/frames" "$O/noise"
        cp --reflink=auto "$y" "$O/frames/$m.yuv" && cp --reflink=auto "$L/frames/$n.audio.npy" "$O/frames/$m.audio.npy" \
            || { echo "adopt: FAILED copy of $n"; rm -f "$O/frames/$m.yuv" "$O/frames/$m.audio.npy"; continue; }
        for e in mp4 rows.npy; do [ -s "$L/$n.$e" ] && cp --reflink=auto "$L/$n.$e" "$O/$m.$e"; done
        python3 -I -c '
import json, sys
d = json.load(open(sys.argv[1]))
d["adopted_from"] = "task 1456, clip %s, job %s" % (d.get("clip"), d.get("job"))
d["clip"] = sys.argv[3]
json.dump(d, open(sys.argv[2], "w"), indent=1)' "$rec" "$O/$m.json.tmp" "$m" && mv "$O/$m.json.tmp" "$O/$m.json" && echo "adopt: $m from $L/$n"
    done
    [ -d "$O/noise" ] && cp -n --reflink=auto "$L"/noise/* "$O/noise/" 2>/dev/null
done
exit 0
