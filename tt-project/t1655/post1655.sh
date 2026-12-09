#!/bin/bash
# post1655.sh <plan>: CPU only, after task 1655's author's-branch job. For each clip of the plan that the job kept
# (FL_A=<label>, default flasha-t1655): the valid check against our clips of task 1644 (rung off and rung on: same
# noise, request, seed, forwards, frames), then the measures of the rule file on both sides, a stills sheet (author,
# ours rung off, ours rung on) and two pairs (author left, ours right). From tt-project/t1642/flpost1642.sh.
# Basis: the 15 s clips are read on the common export (task 1622's export line, arm raw) and the lossless frames.
# The 10 s seed 49 clips of ours have no lossless frames on this host: that cell is read on the driver's own mp4s on
# both sides (as task 1644's wide look read it), and the author's lossless frames are read beside it.
# Everything heavier than a file test runs through fasth3-cpu (one process at a time, 4 threads, nice 19).
# Output: /home/smarton/fasth3/private/flash/firstlast-rung-shapes/author/ (rows-author.txt, stills-*.png, *.mp4).
# Exit 0 = every kept clip read; 1 = a step failed; 4 = a clip is not valid (it is not read).
set -o pipefail
PLAN=${1:?plan}; FL_A=${FL_A:-flasha-t1655}
P=/home/smarton/fasth3/tt-metal; T=$P/tt-project; CPU=$T/harness/bin/fasth3-cpu; PY=$P/python_env/bin/python
TOOLS=$T/t1622/tools; BGK=/home/smarton/chat-run/bgkept.py; PF=/home/smarton/fasth3/data/t1622/frames
A=/home/smarton/fasth3/data/t1655/out/$FL_A; O=/home/smarton/fasth3/data/t1644/out
PRIV=/home/smarton/fasth3/private/flash/firstlast-rung-shapes; OUT=${POST_OUT:-$PRIV/author}; W=${POST_WORK:-/home/smarton/fasth3/data/t1655/post}
ROWS=$OUT/rows-author.txt; LOG=$W/post.log
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
txt="fontfile=$FONT:x=10:y=10:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6"
mkdir -p $OUT $W/fr $W/exp $W/tmp || exit 3
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S %Z') $*" | tee -a $LOG; }
row() { echo "$*" | tee -a $ROWS.new >> $LOG; }
fail=0; bad=0
step() { local n=$1; shift; "$@" >> $LOG 2>&1 </dev/null; local r=$?; [ $r = 0 ] || { say "step $n rc $r"; fail=1; }; return $r; }
: > $ROWS.new
row "task 1655, author's branch 4bf18ea1f153 (label $FL_A) beside our clips of task 1644; written $(TZ=America/Toronto date '+%Y-%m-%d %H:%M %Z') by tt-project/t1655/post1655.sh"

luma() {  # <label> <file: lossless .yuv or an mp4> <width> <height>
  $CPU $PY -I - "$@" <<'EOF'
import subprocess, sys
import numpy as np
label, f, w, h = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
if f.endswith(".yuv"):
    v = np.memmap(f, np.uint8, "r").reshape(-1, h * 3 // 2, w)
    m = np.array([float(v[i, :h].mean()) for i in range(v.shape[0])])
else:
    # the Y plane as the file has it (yuv420p out: no range change), at a quarter of the size
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", f, "-map", "0:v:0", "-vf", "scale=iw/4:ih/4:flags=area",
                          "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], check=True, capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, (h // 4) * 3 // 2, w // 4)
    m = v[:, :h // 4].reshape(v.shape[0], -1).mean(axis=1)
n = len(m); at = [0, 60, 120, 180, 240, n - 1]
d = np.abs(np.diff(m)); lo = int(m.argmin())
print(f"LUMA {label}: frames {n}; mean Y at " + " / ".join(str(i) for i in at if i < n) + ": "
      + " / ".join(f"{m[i]:.1f}" for i in at if i < n) + f"; lowest {m.min():.1f} at frame {lo}; fall from frame 0 "
      f"{m[0] - m.min():.1f}; largest step between two frames {d.max():.1f} at frame {int(d.argmax()) + 1}")
EOF
}
kept() {  # <label> <mp4>
  local j; j=$($CPU $PY -I $BGK "$2" 2>> $LOG | tail -1) || return 1
  [ -n "$j" ] || return 1
  echo "KEPT $1: $j"
}

for tok in $(echo "$PLAN" | tr ',' '\n' | grep -v '^w'); do
  n=$FL_A-$tok
  [ -s $A/$n.json ] || { row ""; row "== $tok: not rendered (no $A/$n.json)"; continue; }
  [[ $tok =~ ^ex4s-z(([0-9]+)x([0-9]+))-n(243|362)-f6-e-s([0-9]+)$ ]] || { say "bad token $tok"; fail=1; continue; }
  z=${BASH_REMATCH[1]}; cw=${BASH_REMATCH[2]}; ch=${BASH_REMATCH[3]}; nf=${BASH_REMATCH[4]}; s=${BASH_REMATCH[5]}
  cell=fl15; [ $nf = 243 ] && cell=fl10
  loff=flashoff-t1644-$cell-$z; lon=flashon-t1644-$cell-$z
  row ""; row "== $tok (canvas $z, $nf frames, seed $s)"
  v=$($PY -I - $z $A/$n.json $O/$loff/$loff-$tok.json $O/$lon/$lon-$tok.json <<'EOF'
import json, sys
z = sys.argv[1]; x, off, on = [json.load(open(p)) for p in sys.argv[2:5]]
keys = ("noise_sha256", "request", "seed", "forwards", "steps_passed", "events_denoise", "frames_shape", "fps")
why = [f"{k} differs from ours rung {lab}" for lab, o in (("off", off), ("on", on)) for k in keys if x.get(k) != o.get(k)]
if x.get("noise_error"): why.append(f"noise_error {x['noise_error']}")
if x.get("warm_up_clip"): why.append("a warm-up clip")
nz = lambda d: str((d.get("noise_sha256") or {}).get("video"))[:16]
print(f"{'VALID' if not why else 'NOT VALID: ' + '; '.join(why)}  noise video {nz(x)} (ours {nz(off)} off, {nz(on)} on)  "
      f"forwards {x.get('events_denoise')}  frames {x.get('frames_shape')}  mode {x.get('mode')}  call {x.get('call_s')} s "
      f"(ours off {off.get('call_s')}, on {on.get('call_s')})  first clip of process {x.get('first_clip_of_process')}  "
      f"host load1 {round((x.get('host') or {}).get('load1', -1), 1)}  tree {str(x.get('tree'))[:12]}  job {x.get('job')}")
EOF
  ) || { say "$tok: the valid check could not run"; fail=1; continue; }
  row "$v"
  case "$v" in VALID*) ;; *) bad=1; continue;; esac
  # the author's common export, from its lossless frames
  ln -sf $A/frames/$n.yuv $W/fr/$n.yuv
  step "export $tok" env CANVAS=$z $CPU $PY -I $TOOLS/export1622.py export $W/fr/$n.yuv $PF/ex4-first-z$z.png $W/exp --arms raw
  ax=$W/exp/$n-raw.mp4; [ -s $ax ] && cp -f $ax $OUT/$n-raw.mp4
  if [ $s = 49 ] || [ ! -s $O/$loff/frames/$loff-$tok.yuv ]; then
    basis="the driver's own mp4s on both sides (ours has no lossless frames here)"
    am=$A/$n.mp4; ooff=$O/$loff/$loff-$tok.mp4; oon=$O/$lon/$lon-$tok.mp4
    la=$am; lo1=$ooff; lo2=$oon
  else
    basis="the common export (arm raw) for kept and stills, the lossless frames for luma"
    am=$ax; ooff=$PRIV/s$s/$loff-$tok-raw.mp4; oon=$PRIV/s$s/$lon-$tok-raw.mp4
    la=$A/frames/$n.yuv; lo1=$O/$loff/frames/$loff-$tok.yuv; lo2=$O/$lon/frames/$lon-$tok.yuv
  fi
  row "basis: $basis"
  for f in $am $ooff $oon; do [ -s $f ] || { say "$tok: missing $f"; fail=1; }; done
  r=$(luma "author" $la $cw $ch 2>> $LOG) && row "$r" || { say "luma author $tok failed"; fail=1; }
  r=$(luma "ours rung off" $lo1 $cw $ch 2>> $LOG) && row "$r" || { say "luma ours off $tok failed"; fail=1; }
  r=$(luma "ours rung on" $lo2 $cw $ch 2>> $LOG) && row "$r" || { say "luma ours on $tok failed"; fail=1; }
  if [ "$la" != "$A/frames/$n.yuv" ]; then
    r=$(luma "author, lossless frames (for the record)" $A/frames/$n.yuv $cw $ch 2>> $LOG) && row "$r" || { say "luma author yuv $tok failed"; fail=1; }
  fi
  r=$(kept "author" $am) && row "$r" || { say "kept author $tok failed"; fail=1; }
  r=$(kept "ours rung off" $ooff) && row "$r" || { say "kept ours off $tok failed"; fail=1; }
  r=$(kept "ours rung on" $oon) && row "$r" || { say "kept ours on $tok failed"; fail=1; }
  if [ "$am" != "$ax" ] && [ -s $ax ]; then r=$(kept "author, common export (for the record)" $ax) && row "$r" || { say "kept author export $tok failed"; fail=1; }; fi
  # stills: five frames a row; rows author, ours rung off, ours rung on
  last=$((nf - 1)); mid=240; [ $nf = 243 ] && mid=180
  pick="select='eq(n\,0)+eq(n\,60)+eq(n\,120)+eq(n\,$mid)+eq(n\,$last)'"
  if [ $cw -gt $ch ]; then ts=640:280; ps=640:280; else ts=256:448; ps=640:1120; fi
  step "stills $tok" $CPU ffmpeg -v error -y -threads 4 -i $am -i $ooff -i $oon -filter_complex \
    "[0:v]$pick,scale=$ts,tile=5x1,drawtext=text='author 4bf18ea1f153  s$s  frames 0 60 120 $mid $last':$txt[a];[1:v]$pick,scale=$ts,tile=5x1,drawtext=text='ours rung off':$txt[b];[2:v]$pick,scale=$ts,tile=5x1,drawtext=text='ours rung on':$txt[c];[a][b][c]vstack=inputs=3" \
    -frames:v 1 -update 1 $OUT/stills-$z-n$nf-s$s.png
  for r in off on; do
    x=$ooff; [ $r = on ] && x=$oon
    step "pair $tok $r" $CPU ffmpeg -v error -y -threads 4 -i $am -i $x -filter_complex \
      "[0:v]scale=$ps,drawtext=text='author 4bf18ea1f153  s$s':$txt[a];[1:v]scale=$ps,drawtext=text='ours rung $r (task 1644)  s$s':$txt[b];[a][b]hstack=inputs=2" \
      $X264 -an $W/tmp/pair.mp4 && mv -f $W/tmp/pair.mp4 $OUT/$z-n$nf-s$s-author-left-ours-$r-right.mp4
  done
  row "files: $OUT/stills-$z-n$nf-s$s.png  $OUT/$z-n$nf-s$s-author-left-ours-{off,on}-right.mp4  author's clip $A/$n.mp4"
done
mv -f $ROWS.new $ROWS
say "post1655: rows in $ROWS; fail=$fail not-valid=$bad"
[ $fail = 0 ] || exit 1
[ $bad = 0 ] || exit 4
exit 0
