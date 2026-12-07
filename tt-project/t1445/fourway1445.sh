#!/bin/bash
# Task #1445, cell fourway-4s: the 4 s (107 frames) start-picture clip of the hedgehog scene from the same start noise as
# arm A (author's branch) | arm O (port, speed defaults off) | arm S (port as served) | the CPU reference of task 1446
# (the authors' code). Per seed: the whole-window shift (shift.py), the flicker and sharpness rows (method.py of
# chat-run, read only) and two stacked crop sheets (sign text, leaves), rows in the order A, O, S, reference.
#   fourway1445.sh [seed...]      (default 44 42)
# Writes $R/post/FOURWAY-s<seed>.txt and $R/post/fourway/. CPU only, one process at a time through fasth3-cpu.
# Task 1446's folder is only read. A clip that is missing is named in the table and left out of the sheets.
T=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1445; W=$R/scratch/twin; O=$R/post/fourway
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; D46=/home/smarton/fasth3/data/t1446
mkdir -p $O || exit 3
ref() { case $1 in 42) echo $D46/ref-yyz2-c28u02-s42;; 43) echo $D46/ref-yyz2-b20u20-s43;; 44) echo $D46/ref-yyz2-d30u08-s44;; esac; }
sha() { sha256sum "$1" 2>/dev/null | cut -c1-16; }
for s in ${@:-44 42}; do
    out=$R/post/FOURWAY-s$s.txt; : > $out.tmp; clips=; names=
    echo "fourway 4 s (107 frames), hedgehog start picture, seed $s, $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')" >> $out.tmp
    echo "start noise (video, sha256 first 16): A $(sha $R/out/flasha2/noise/flashA-ex4a-n107-s$s-video.npy) O $(sha $R/out/flasho3/noise/flashO-ex4a-n107-s$s-video.npy) S $(sha $R/out/flashs3/noise/flashS-ex4a-n107-s$s-video.npy); the reference's: $D46/noise-s$s.cmp" >> $out.tmp
    for a in A O S ref; do
        if [ $a = ref ]; then c=$(ref $s)/authors-export.mp4; else c=$R/post/clips/flash$a-ex4s-n107-f6-a-s$s-raw.mp4; fi
        if [ ! -s "$c" ]; then echo "arm $a: no clip ($c)" >> $out.tmp; continue; fi
        clips="$clips $c"; names="$names $a"
        [ -s $O/shift-$a-s$s.jsonl ] || "$CPU" "$PY" -I $W/shift.py "$c" > $O/shift-$a-s$s.jsonl 2> $O/shift-$a-s$s.err
        [ -s $O/method-$a-s$s.txt ] || "$CPU" "$PY" -I "$CHAT/method.py" "$PIC" $O/method-$a-s$s.json "$c" > $O/method-$a-s$s.txt 2> $O/method-$a-s$s.err
        "$PY" -I - $a $O/shift-$a-s$s.jsonl >> $out.tmp <<'EOF'
import json, sys
a, f = sys.argv[1], sys.argv[2]
try:
    d = json.loads(open(f).readline())
except Exception as e:
    print(f"arm {a}: shift not read ({e})"); sys.exit(0)
for w in ("text", "leaves"):
    sh = d[w]["shift_vs_f0_dx_dy"]; k = max(sh, key=lambda k: abs(sh[k][0]) + abs(sh[k][1]))
    print(f"arm {a} shift {w}: largest dx/dy {sh[k][0]:+.2f}/{sh[k][1]:+.2f} px at frame {k}, last frame {sh[max(sh, key=int)]}, "
          f"step mean {d[w]['step_shift_mean_px']} max {d[w]['step_shift_max_px']} px a frame (frame {d[w]['step_shift_max_frame']})")
EOF
        echo "arm $a flicker: $(head -n 1 $O/method-$a-s$s.txt | cut -d' ' -f2- | cut -c1-330)" >> $out.tmp
    done
    if [ -n "$clips" ]; then
        "$CPU" "$PY" -I $W/cropsheet.py $O/text-s$s.jpg 1150 300 192 0,8,24,48,72,96,106 $clips > $O/sheet-s$s.log 2>&1
        "$CPU" "$PY" -I $W/cropsheet.py $O/leaves-s$s.jpg 0 270 192 0,8,24,48,72,96,106 $clips >> $O/sheet-s$s.log 2>&1
        echo "sheets (rows:$names; frames 0,8,24,48,72,96,106; 2x): $O/text-s$s.jpg $O/leaves-s$s.jpg" >> $out.tmp
    fi
    mv $out.tmp $out; cat $out
done
