#!/bin/bash
# flpost1642.sh: task 1642's CPU steps of the 15 s first + last read (coordinator update of 07:45 EST 12-09), after
# chain fl1 ended. On the project host through fasth3-cpu. Per shape (1536x672, 768x1344) whose author's clip is there:
#   1 valid: the author's clip (label flasha-fl15) has the request, the 6 forwards and the start noise sha256 of task
#     1622's clips (rung off and rung on) -> <work>/valid-<size>.txt; a clip that differs is not read
#   2 one encode for every clip: the author's frames go through task 1622's own export line (tools/export1622.py
#     export --arms raw, CANVAS=<size>), the line that made our -raw.mp4 in firstlast-rung-shapes
#   3 mean luma (Y plane of the lossless frames) at frames 0, 60, 120, 240 and the last, author / ours off / ours on
#   4 kept_min: /home/smarton/chat-run/bgkept.py on the author's export; ours from task 1622's own bgkept records
#   5 stills (frames 0, 60, 120, 240, last; author row over ours off over ours on) and pairs (author left, ours
#     right, labelled, 1280 px wide), one with ours rung off and one with ours rung on
# Exit 0 = every step ran on at least one shape; 20 = no author's clip; 1 = a step failed (the log names it).
# Test hooks: FL_AUTH, FL_A, FL_WORK, FL_PRIV, FL_OUTD.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; T=$P/tt-project; D=$T/t1642; Q=/home/smarton/fasth3/data/t1642; O=/home/smarton/fasth3/data/t1622
A=${FL_A:-flasha-fl15}; AUTH=${FL_AUTH:-$Q/out/flasha-fl15}
W=${FL_WORK:-$Q/fl15}; PRIV=${FL_PRIV:-/home/smarton/fasth3/private/flash/kf15-1c-vs-author/firstlast15}
OUTD=${FL_OUTD:-$D}; OURS=/home/smarton/fasth3/private/flash/firstlast-rung-shapes
CPU=$T/harness/bin/fasth3-cpu; PY=$P/python_env/bin/python; TOOLS=$T/t1622/tools; BGK=/home/smarton/chat-run/bgkept.py
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
mkdir -p $W/fr $W/clips $W/tmp/exp $PRIV || exit 3
LOG=$W/post.log; fail=0; seen=0; : > $OUTD/rows-fl15.txt.tmp
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S %Z') $*" | tee -a $LOG; }
step() { local n=$1; shift; "$@" >> $LOG 2>&1 </dev/null; local r=$?; say "step $n rc $r"; [ $r = 0 ] || fail=1; return $r; }
txt="fontfile=$FONT:x=10:y=10:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6"

for z in 1536x672 768x1344; do
  tok=ex4s-z$z-n362-f6-e-s44; n=$A-$tok; off=flashoff-t1622-fl15-$z; on=flashon-t1622-fl15-$z
  [ -s $AUTH/$n.json ] && [ -s $AUTH/frames/$n.yuv ] || { say "$z: no author's clip ($AUTH/$n.json)"; echo "$z: no author's clip" >> $OUTD/rows-fl15.txt.tmp; continue; }
  seen=$((seen + 1))
  # 1 valid
  $PY -I - $z $AUTH/$n.json $O/out/$off/$off-$tok.json $O/out/$on/$on-$tok.json > $W/valid-$z.txt <<'EOF'
import json, sys
z, x, off, on = sys.argv[1], *[json.load(open(f)) for f in sys.argv[2:5]]
bad = []
for name, y in (("rung off", off), ("rung on", on)):
    bad += [f"{k} ({name})" for k in ("noise_sha256", "request", "seed", "forwards", "steps_passed", "events_denoise", "frames_shape", "fps")
            if x.get(k) != y.get(k)]
if x.get("noise_error") or x.get("warm_up_clip"):
    bad.append("noise_error or warm-up clip")
print(f"{z}: {'VALID' if not bad else 'NOT VALID: ' + ', '.join(bad)}  noise video {str(x['noise_sha256'].get('video'))[:16]} "
      f"(ours {str(off['noise_sha256'].get('video'))[:16]})  forwards {x.get('events_denoise')}  frames {x.get('frames_shape')}  mode {x.get('mode')}  "
      f"call {x.get('call_s')} s (ours off {off.get('call_s')} s, on {on.get('call_s')} s)  tree {str(x.get('tree'))[:12]}  job {x.get('job')}")
EOF
  cat $W/valid-$z.txt | tee -a $LOG >> $OUTD/rows-fl15.txt.tmp
  grep -q ': VALID' $W/valid-$z.txt || { say "$z: not valid, not read"; fail=1; continue; }
  # 2 the author's frames through task 1622's export line
  if [ ! -s $W/clips/$n-raw.mp4 ]; then
    ln -sf $AUTH/frames/$n.yuv $W/fr/$n.yuv
    step export-$z env CANVAS=$z $CPU $PY -I $TOOLS/export1622.py export $W/fr/$n.yuv $O/frames/ex4-first-z$z.png $W/tmp/exp --arms raw \
      && [ -s $W/tmp/exp/$n-raw.mp4 ] && mv $W/tmp/exp/$n-raw.mp4 $W/clips/$n-raw.mp4
  fi
  a=$W/clips/$n-raw.mp4; b=$OURS/$off-$tok-raw.mp4; c=$OURS/$on-$tok-raw.mp4
  [ -s $a ] && [ -s $b ] && [ -s $c ] || { say "$z: an export is missing"; fail=1; continue; }
  # 3 mean luma from the lossless frames
  $CPU $PY -I - $z $AUTH/frames/$n.yuv $O/out/$off/frames/$off-$tok.yuv $O/out/$on/frames/$on-$tok.yuv >> $OUTD/rows-fl15.txt.tmp 2>> $LOG <<'EOF' || { say "$z: luma failed"; fail=1; }
import sys
import numpy as np
z = sys.argv[1]; w, h = [int(v) for v in z.split("x")]
for label, f in zip(("author", "ours rung off", "ours rung on"), sys.argv[2:]):
    v = np.memmap(f, np.uint8, "r").reshape(-1, h * 3 // 2, w)
    m = np.array([float(v[i, :h].mean()) for i in range(v.shape[0])])
    at = [0, 60, 120, 240, v.shape[0] - 1]
    print(f"LUMA {z} {label}: frames {v.shape[0]}; mean Y at 0 / 60 / 120 / 240 / last: " + " / ".join(f"{m[i]:.1f}" for i in at)
          + f"; lowest {m.min():.1f} at frame {int(m.argmin())}; largest step between two frames {np.abs(np.diff(m)).max():.1f} at frame {int(np.abs(np.diff(m)).argmax()) + 1}")
EOF
  # 4 kept_min
  ( $CPU $PY -I $BGK $a > $W/bgkept-$z.json.tmp 2>> $LOG </dev/null && mv $W/bgkept-$z.json.tmp $W/bgkept-$z.json ) || { say "$z: bgkept failed"; fail=1; }
  { echo "KEPT $z author: $(cat $W/bgkept-$z.json 2>/dev/null)"
    echo "KEPT $z ours rung off: $(cat $O/post/fl15-$z/bgkept/$off-$tok-raw.json 2>/dev/null)"
    echo "KEPT $z ours rung on: $(cat $O/post/fl15-$z/bgkept/$on-$tok-raw.json 2>/dev/null)"; } >> $OUTD/rows-fl15.txt.tmp
  # 5 stills and pairs
  case $z in 1536x672) ts=640:280; ps=640:280;; *) ts=256:448; ps=640:1120;; esac
  pick="select='eq(n\,0)+eq(n\,60)+eq(n\,120)+eq(n\,240)+eq(n\,361)'"
  step stills-$z $CPU ffmpeg -v error -y -threads 4 -i $a -i $b -i $c -filter_complex \
    "[0:v]$pick,scale=$ts,tile=5x1,drawtext=text='author $z frames 0 60 120 240 361':$txt[a];[1:v]$pick,scale=$ts,tile=5x1,drawtext=text='ours rung off':$txt[b];[2:v]$pick,scale=$ts,tile=5x1,drawtext=text='ours rung on':$txt[c];[a][b][c]vstack=inputs=3" \
    -frames:v 1 -update 1 $PRIV/stills-$z.png
  for r in off on; do
    [ $r = off ] && x=$b || x=$c
    step pair-$z-$r $CPU ffmpeg -v error -y -threads 4 -i $a -i $x -filter_complex \
      "[0:v]scale=$ps,drawtext=text='author 4bf18ea1f153':$txt[a];[1:v]scale=$ps,drawtext=text='ours rung $r (task 1622)':$txt[b];[a][b]hstack=inputs=2" \
      $X264 -an $PRIV/$z-author-left-ours-$r-right.tmp.mp4 && mv $PRIV/$z-author-left-ours-$r-right.tmp.mp4 $PRIV/$z-author-left-ours-$r-right.mp4
  done
done
mv $OUTD/rows-fl15.txt.tmp $OUTD/rows-fl15.txt; cut -c1-260 $OUTD/rows-fl15.txt
[ $seen -gt 0 ] || { say "STOP: no author's clip under $AUTH"; exit 20; }
say "first+last post ends with $fail ($seen shapes)"
exit $fail
