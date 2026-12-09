#!/bin/bash
# cam10post1642.sh: task 1642's CPU steps of the camera10 read (RULE-camera10.txt), after chain cam1 ended. On the
# project host through fasth3-cpu (one process at a time, 4 threads, nice 19).
#   1 valid: the author's clip of each seed (label flasha-cam10) has the request, the 6 forwards and the start noise
#     sha256 of task 1623's base-arm clip (label flasho10) -> <work>/valid.txt; a seed that differs is not read
#   2 one encode for every clip: the two drivers write different mp4 (task 1623's: Constrained Baseline, about
#     7 Mbit/s; the author's tree: High, about 0.6 Mbit/s), so both arms are exported anew from their lossless frames
#     with the one export line of task 1345 (measure1345.py export --arms raw: libx264 veryfast crf 17, no B-frames)
#   3 sway.py and xc.py (task 1623's, copies unchanged) on the six exports -> sway-cam10.txt, xc-cam10.txt
#   4 stills: frames 0, 60, 120, 180, 242, whole frame and the sign crop (640x224 at 0,0), author row over ours
#   5 pairs: author left, ours right, labelled, 1280 px wide, one encode
# Exit 0 = every step ran; 20 = no author's clip; 21 = no seed is valid; 1 = a step failed (the log names it).
# Test hooks: CAM10_AUTH, CAM10_A, CAM10_WORK, CAM10_PRIV, CAM10_OUTD.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; T=$P/tt-project; D=$T/t1642; Q=/home/smarton/fasth3/data/t1642
OURS=/home/smarton/fasth3/data/t1623/clips/flasho10; B=flasho10
AUTH=${CAM10_AUTH:-$Q/out/flasha-cam10}; A=${CAM10_A:-flasha-cam10}
W=${CAM10_WORK:-$Q/cam10}; PRIV=${CAM10_PRIV:-/home/smarton/fasth3/private/flash/kf15-1c-vs-author/camera10}
OUTD=${CAM10_OUTD:-$D}
CPU=$T/harness/bin/fasth3-cpu; PY=$P/python_env/bin/python; M5=$T/t1345/measure1345.py
PIC=/home/smarton/fasth3/data/t1444/frames/ex4-first.png
REQ=ex4s-n243-f6-a; SEEDS="42 43 45"
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
mkdir -p $W/fr $W/clips $W/tmp/exp $PRIV || exit 3
LOG=$W/post.log; fail=0
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S %Z') $*" | tee -a $LOG; }
step() { local n=$1; shift; "$@" >> $LOG 2>&1 </dev/null; local r=$?; say "step $n rc $r"; [ $r = 0 ] || fail=1; return $r; }
cmp -s $D/sway.py $T/t1623/sway.py && cmp -s $D/xc.py $T/t1623/xc.py || { say "sway.py or xc.py differs from task 1623's"; exit 3; }

# 1 valid
$PY -I - $AUTH $A $OURS $B $REQ $SEEDS > $W/valid.txt.tmp <<'EOF'
import json, os, sys
auth, a, ours, b, req = sys.argv[1:6]
good = []
for s in sys.argv[6:]:
    fa, fb = f"{auth}/{a}/{a}-{req}-s{s}.json" if os.path.isdir(f"{auth}/{a}") else f"{auth}/{a}-{req}-s{s}.json", f"{ours}/{b}-{req}-s{s}.json"
    if not os.path.exists(fa):
        print(f"s{s}: no author's record {fa}"); continue
    x, y = json.load(open(fa)), json.load(open(fb))
    bad = [k for k in ("noise_sha256", "request", "seed", "forwards", "steps_passed", "events_denoise", "frames_shape", "fps", "mode")
           if x.get(k) != y.get(k)]
    if x.get("noise_error") or x.get("warm_up_clip"):
        bad.append("noise_error or warm-up clip")
    print(f"s{s}: {'VALID' if not bad else 'NOT VALID: ' + ', '.join(bad)}  noise video {str(x['noise_sha256'].get('video'))[:16]} "
          f"(ours {str(y['noise_sha256'].get('video'))[:16]})  forwards {x.get('events_denoise')}  frames {x.get('frames_shape')}  "
          f"call {x.get('call_s')} s (ours {y.get('call_s')} s)  tree {str(x.get('tree'))[:12]} (ours {str(y.get('tree'))[:12]})  job {x.get('job')}")
    if not bad:
        good.append(s)
print("GOOD " + " ".join(good))
EOF
mv $W/valid.txt.tmp $W/valid.txt; cat $W/valid.txt >> $LOG
GOOD=$(sed -n 's/^GOOD //p' $W/valid.txt)
grep -q VALID $W/valid.txt || { say "STOP: no author's clip under $AUTH"; exit 20; }
[ -n "$GOOD" ] || { say "STOP: no seed is valid (valid.txt)"; exit 21; }
say "valid seeds: $GOOD"

# 2 one export for every clip
adir() { [ -d $AUTH/$A ] && echo $AUTH/$A || echo $AUTH; }
raw() {  # raw <folder with frames/> <clip name>
  local n=$2
  [ -s $W/clips/$n-raw.mp4 ] && return 0
  [ -s $1/frames/$n.yuv ] || { say "no frames $1/frames/$n.yuv"; fail=1; return 1; }
  ln -sf $1/frames/$n.yuv $W/fr/$n.yuv
  step export-$n $CPU $PY -I $M5 export $W/fr/$n.yuv $PIC $W/tmp/exp --arms raw && [ -s $W/tmp/exp/$n-raw.mp4 ] && mv $W/tmp/exp/$n-raw.mp4 $W/clips/$n-raw.mp4
}
fa=(); fb=()
for s in $GOOD; do
  raw $(adir) $A-$REQ-s$s && fa+=($W/clips/$A-$REQ-s$s-raw.mp4)
  raw $OURS $B-$REQ-s$s && fb+=($W/clips/$B-$REQ-s$s-raw.mp4)
done
[ ${#fa[@]} -gt 0 ] && [ ${#fa[@]} = ${#fb[@]} ] || { say "STOP: exports missing (${#fa[@]} author's, ${#fb[@]} ours)"; exit 1; }

# 3 the camera read on the exports; ours also on task 1623's own mp4 is on record (tt-project/t1623/sway-flasho10.txt)
( $CPU $PY $D/sway.py "${fa[@]}" "${fb[@]}" > $OUTD/sway-cam10.txt.tmp 2>> $LOG && mv $OUTD/sway-cam10.txt.tmp $OUTD/sway-cam10.txt ) || { say "sway failed"; fail=1; }
( $CPU $PY $D/xc.py "${fa[@]}" "${fb[@]}" > $OUTD/xc-cam10.txt.tmp 2>> $LOG && mv $OUTD/xc-cam10.txt.tmp $OUTD/xc-cam10.txt ) || { say "xc failed"; fail=1; }
cat $OUTD/sway-cam10.txt $OUTD/xc-cam10.txt | tee -a $LOG | cut -c1-200

# 4 stills and 5 pairs
txt="fontfile=$FONT:x=10:y=10:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6"
pick="select='eq(n\,0)+eq(n\,60)+eq(n\,120)+eq(n\,180)+eq(n\,242)'"
for s in $GOOD; do
  l=$W/clips/$A-$REQ-s$s-raw.mp4; r=$W/clips/$B-$REQ-s$s-raw.mp4
  step stills-s$s $CPU ffmpeg -v error -y -threads 4 -i $l -i $r -filter_complex \
    "[0:v]$pick,scale=640:366,tile=5x1,drawtext=text='author 4bf18ea1f153 s$s frames 0 60 120 180 242':$txt[a];[1:v]$pick,scale=640:366,tile=5x1,drawtext=text='ours (task 1623 base arm) s$s':$txt[b];[a][b]vstack=inputs=2" \
    -frames:v 1 -update 1 $PRIV/stills-s$s.png
  step sign-s$s $CPU ffmpeg -v error -y -threads 4 -i $l -i $r -filter_complex \
    "[0:v]$pick,crop=640:224:0:0,tile=5x1,drawtext=text='author s$s sign crop frames 0 60 120 180 242':$txt[a];[1:v]$pick,crop=640:224:0:0,tile=5x1,drawtext=text='ours s$s sign crop':$txt[b];[a][b]vstack=inputs=2" \
    -frames:v 1 -update 1 $PRIV/sign-s$s.png
  step pair-s$s $CPU ffmpeg -v error -y -threads 4 -i $l -i $r -filter_complex \
    "[0:v]scale=640:366,drawtext=text='author 4bf18ea1f153 s$s':$txt[a];[1:v]scale=640:366,drawtext=text='ours (task 1623 base arm) s$s':$txt[b];[a][b]hstack=inputs=2" \
    $X264 -an $PRIV/s$s-author-left-ours-right.tmp.mp4 && mv $PRIV/s$s-author-left-ours-right.tmp.mp4 $PRIV/s$s-author-left-ours-right.mp4
done
say "cam10 post ends with $fail"
exit $fail
