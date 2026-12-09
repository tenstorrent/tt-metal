#!/bin/bash
# post1642.sh <run folder of the chain> [<chain name, default chain1642>]: task 1642's CPU steps after the author's
# clips are rendered (chain1642.sh). It waits for the chain's rc file, then, on the project host through fasth3-cpu
# (one process at a time, 4 threads, nice 19; the same script and host as task 1573's own rows, so the rows are like
# for like):
#   1 valid base: the author's clip of each seed has 1c's start noise (sha256), size and length -> post/valid.txt
#   2 stills: frames 0, 120, 240, 361 of author / 1a / 1c per seed -> <private>/stills-s<seed>.png (same take, by eye)
#   3 camera read: measure1642.sh on the author's clips (task 1623's sway.py and xc.py)
#   4 rows: tt-project/t1573/qual1573.sh, base = author, arm = 1c; then base = author, arm = 1a. The per-clip
#     measures of 1a and 1c are task 1573's own (a copy of its pairs-1573/m), only the author's clips are measured anew.
#   5 VBench of the author's three raw exports through fasth3-score (never on the project host), beside step 4b
#   6 pairs, one encode each from the raw exports, 1280 px wide: colour videos on top, each one's difference video
#     (frame minus the one before, absolute per channel, times 8) directly below: author left / 1c right, 1a left / 1c right
# Writes under /home/smarton/fasth3/data/t1642/{qroot,post} and <private> = /home/smarton/fasth3/private/flash/kf15-1c-vs-author.
# Exit 0 = every step ran; 20 = the chain failed or kept under 3 clips; 21 = a base is not valid; 1 = a step failed
# (post/post.log names it; the steps after it still run).
# Launch: ttp detach --idle-ok "waits on the blx04 broker chain, then 4 threads through fasth3-cpu" post1642 -- bash tt-project/t1642/post1642.sh <run folder>
set -o pipefail
RUN=${1:?run folder}; CH=${2:-chain1642}
P=/home/smarton/fasth3/tt-metal; T=$P/tt-project; D=$T/t1642; Q=/home/smarton/fasth3/data/t1642
L=/home/smarton/fasth3/data/t1573/lane-yyz2-c21u08
PRIV=/home/smarton/fasth3/private/flash/kf15-1c-vs-author
CPU=$T/harness/bin/fasth3-cpu; PY=$P/python_env/bin/python
A=flasha-r1; C=flashon-f1c-r2; B=flashoff-f1a-r2; REQ=ex4s-n362-f6-a; SEEDS="44 42 43"
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
mkdir -p $Q/post $Q/qroot/out $PRIV || exit 3
LOG=$Q/post/post.log; fail=0
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S %Z') $*" | tee -a $LOG; }
step() { local n=$1; shift; local t=$SECONDS rc=0; "$@" >> $LOG 2>&1 || rc=$?; say "step $n rc $rc $((SECONDS - t))s"; [ $rc = 0 ] || fail=1; return $rc; }

# 0 the chain
w=0; while [ ! -s $RUN/$CH.rc ] && [ $w -lt 5400 ]; do sleep 30; w=$((w + 30)); done
crc=$(cat $RUN/$CH.rc 2>/dev/null | tr -dc '0-9' | cut -c1-3); n=$(ls $Q/out/$A/$A-$REQ-s4[234].json 2>/dev/null | grep -c . || true)
say "chain rc ${crc:-none} after ${w}s of waiting, $n author clips"
[ "$crc" = 0 ] && [ "$n" = 3 ] || { say "STOP: the chain did not end with three clips"; exit 20; }

# 1 valid base
$PY -I - $Q/out/$A/$A $L/out/$C/$C $L/out/$B/$B $REQ > $Q/post/valid.txt.tmp 2>> $LOG <<'EOF'
import json, sys
a, c, b, req = sys.argv[1:5]; bad = 0
for s in (44, 42, 43):
    ja, jc, jb = (json.load(open(f"{p}-{req}-s{s}.json")) for p in (a, c, b))
    same = ja.get("noise_sha256") == jc.get("noise_sha256") and ja.get("noise_sha256")
    same_a = ja.get("noise_sha256") == jb.get("noise_sha256")
    shape = ja.get("frames_shape") == jc.get("frames_shape") == [362, 1152, 1344]
    reqs = ja.get("request") == jc.get("request")
    ok = bool(same) and shape and reqs and ja.get("forwards") == jc.get("forwards") == 6 and not ja.get("noise_error")
    bad += not ok
    h = ja.get("host") or {}
    print(f"seed {s}: {'VALID' if ok else 'NOT VALID'}: start noise {'the same' if same else 'DIFFERS'} "
          f"(video {str((ja.get('noise_sha256') or {}).get('video'))[:12]} / 1c {str((jc.get('noise_sha256') or {}).get('video'))[:12]}), "
          f"frames {ja.get('frames_shape')}, request {ja.get('request')}, forwards {ja.get('forwards')}, mode {ja.get('mode')!r}; "
          f"author job {ja.get('job')} tree {str(ja.get('tree'))[:12]} rendered_by {ja.get('rendered_by')} bucket {ja.get('bucket')} "
          f"call_s {ja.get('call_s')} at host load1 {round(h.get('load1', -1), 1)}; first clip of process {ja.get('first_clip_of_process')}; "
          f"1c job {jc.get('job')} call_s {jc.get('call_s')} at load1 {round((jc.get('host') or {}).get('load1', -1), 1)}; "
          f"1a noise {'the same' if same_a else 'DIFFERS'}, job {jb.get('job')} call_s {jb.get('call_s')} at load1 {round((jb.get('host') or {}).get('load1', -1), 1)}")
sys.exit(1 if bad else 0)
EOF
vrc=$?; mv $Q/post/valid.txt.tmp $Q/post/valid.txt; cat $Q/post/valid.txt >> $LOG; say "step valid rc $vrc"
[ $vrc = 0 ] || { say "STOP: a base is not valid (post/valid.txt)"; exit 21; }

# 2 stills (same take, by eye): a row per frame, columns author / 1a / 1c
for s in $SEEDS; do
  k=$REQ-s$s; txt="fontfile=$FONT:x=10:y=10:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6"
  sel="select='eq(n\,0)+eq(n\,120)+eq(n\,240)+eq(n\,361)',scale=640:366"
  step stills-$s $CPU ffmpeg -v error -y -threads 4 -i $Q/out/$A/$A-$k.mp4 -i $L/out/$B/$B-$k.mp4 -i $L/out/$C/$C-$k.mp4 -filter_complex \
    "[0:v]$sel,drawtext=text='author s$s':$txt,tile=1x4[a];[1:v]$sel,drawtext=text='1a s$s':$txt,tile=1x4[b];[2:v]$sel,drawtext=text='1c s$s':$txt,tile=1x4[c];[a][b][c]hstack=inputs=3" \
    -frames:v 1 -update 1 $PRIV/stills-s$s.png
done

# 3 camera read of the author's clips
step camera $CPU bash $D/measure1642.sh $A=$Q/out

# 4 rows
for l in $C $B; do [ -e $Q/qroot/out/$l ] || ln -s $L/out/$l $Q/qroot/out/$l; done
[ -e $Q/qroot/out/$A ] || ln -s $Q/out/$A $Q/qroot/out/$A
QP=$Q/qroot/out/pairs-1573
if [ ! -d $QP/m ]; then mkdir -p $QP && cp -a --reflink=auto $L/out/pairs-1573/m $QP/m.part && mv $QP/m.part $QP/m || { say "STOP: no copy of task 1573's per-clip measures"; exit 1; }; fi
export T1526_ROOT=$Q/qroot QUAL_PAIRS=$QP
QUAL_LEFT="author 4bf18ea1f153" QUAL_RIGHT="1c 111360 floor" step qual-1c $CPU bash $T/t1573/qual1573.sh $C $A -

# 5 VBench of the author's raw exports, beside the second rows run (the scoring runs on another host)
mkdir -p $QP/vb; : > $Q/post/vb1642.list
for s in $SEEDS; do f=$QP/m/clips/$A-$REQ-s$s-raw.mp4; [ -s $f ] && echo "$f vb1642-$A-s$s subject_consistency,background_consistency,imaging_quality $QP/vb/$A-s$s.log" >> $Q/post/vb1642.list; done
( rc=0; $T/harness/bin/fasth3-score --list $Q/post/vb1642.list > $Q/post/vb.out 2>&1 || rc=$?; echo $rc > $Q/post/vb.rc ) &
VBPID=$!

QUAL_LEFT="author 4bf18ea1f153" QUAL_RIGHT="1a as served" step qual-1a $CPU bash $T/t1573/qual1573.sh $B $A -

# 6 pairs at 1280 px, one encode from the raw exports; the full-size pages and the crops of step 4 beside them
pair() {  # pair <seed> <left label> <left text> <right label> <right text> <out name>
  local s=$1 l=$QP/m/clips/$2-$REQ-s$1-raw.mp4 r=$QP/m/clips/$4-$REQ-s$1-raw.mp4
  local txt="fontfile=$FONT:x=12:y=12:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6"
  step pair-$6-s$s $CPU ffmpeg -v error -y -threads 4 -i $l -i $r -filter_complex \
    "[0:v]split[l0][l1];[1:v]split[r0][r1];[l0]scale=640:366,drawtext=text='$3 s$s':$txt[a];[r0]scale=640:366,drawtext=text='$5 s$s':$txt[b];[l1]$DIFF,scale=640:366,drawtext=text='$3 difference x8':$txt[c];[r1]$DIFF,scale=640:366,drawtext=text='$5 difference x8':$txt[d];[a][b]hstack=inputs=2[t];[c][d]hstack=inputs=2[u];[t][u]vstack=inputs=2,format=yuv420p" \
    $X264 -an $PRIV/s$s-$6.mp4.tmp.mp4 && mv $PRIV/s$s-$6.mp4.tmp.mp4 $PRIV/s$s-$6.mp4
}
for s in $SEEDS; do
  pair $s $A author $C 1c author-left-1c-right
  pair $s $B 1a $C 1c 1a-left-1c-right
  k=$REQ-s$s
  for w in signtext leaves fur; do
    cp -f $QP/$C-vs-$A/look/$k-$w.png $PRIV/s$s-$w-start-author-1c.png 2>> $LOG || fail=1
    cp -f $QP/$B-vs-$A/look/$k-$w.png $PRIV/s$s-$w-start-author-1a.png 2>> $LOG || fail=1
  done
  cp -f $QP/$C-vs-$A/look/$k-page.mp4 $PRIV/s$s-author-left-1c-right-full.mp4 2>> $LOG || fail=1
done
cp -f $QP/QUAL-1573-$C-vs-$A.txt $QP/QUAL-1573-$B-vs-$A.txt $L/out/pairs-1573/QUAL-1573-$C-vs-$B.txt $Q/post/ 2>> $LOG || fail=1

wait $VBPID; say "vbench: fasth3-score exit $(cat $Q/post/vb.rc 2>/dev/null) (75: no scoring route took the rows)"
grep -ah '^VB {' $QP/vb/$A-s4[234].log > $Q/post/vb-author.txt 2>/dev/null; say "vbench rows: $(grep -c . $Q/post/vb-author.txt)"
say "post ends with $fail"
exit $fail
