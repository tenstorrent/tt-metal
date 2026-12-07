#!/bin/bash
# task 1443: the CPU-only post step of a label's clips (no device, no model).
# usage: tt-project/harness/bin/fasth3-cpu bash tt-project/t1443/post1443.sh <step> ...
#   export <label>...       each $R/out/<label>/<label>-<token>.yuv -> $CL/<label>-<token>.mp4, the raw export:
#                           x264 veryfast crf 17, bframes=0 mbtree=0, H3's colour tags, no filter, no audio; and
#                           $CL/<label>-<token>-diff.mp4: the clip with |frame n - frame n-1| x8 per channel under it
#   pair <A> <B> <token>    $PR/pair-<A>-<B>-<token>.mp4: A | B (each 640x366) and their frame differences x8 under them
#   encode <label> <token>  the encode row's arms from that clip's raw frames, in $EN:
#                           nov = x264 ultrafast crf 20 (serving's stream encode until its commit 95bbdca53 of 11-30),
#                           now = serving's export today: hqdn3d=0.0001:0.0001:6:4.5, then veryfast crf 17
# Every encode is made once from the job's own yuv420p frames (1344x768, 24 fps); nothing is encoded twice.
set -u
R=/home/smarton/fasth3/data/t1443
OUTD=/home/smarton/fasth3/private/blur-olderos/twopass/t1443
CL=$OUTD/clips PR=$OUTD/pairs EN=$OUTD/encode
F=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf
TAGS=colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv
IN=(-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24)
FF=(ffmpeg -v error -y -threads 4 -filter_threads 4)
DIFF="format=gbrp,tblend=all_mode=difference,lutrgb=r=val*8:g=val*8:b=val*8,format=yuv420p"
mkdir -p "$CL" "$PR" "$EN"
dt() { echo "drawtext=fontfile=$F:text='$1':x=8:y=8:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6"; }
enc() { # yuv out preset crf [filter]
  local yuv=$1 out=$2 preset=$3 crf=$4 vf=${5:-}
  [ -s "$out" ] && { echo "have $out"; return 0; }
  "${FF[@]}" "${IN[@]}" -i "$yuv" -an ${vf:+-vf "$vf"} -c:v libx264 -preset "$preset" -crf "$crf" -pix_fmt yuv420p \
    -x264-params "$TAGS:bframes=0:mbtree=0" -r 24 -f mp4 "$out.tmp" && mv "$out.tmp" "$out" \
    && echo "made $out $(stat -c %s "$out") bytes"
}
withdiff() { # clip label out
  [ -s "$3" ] && { echo "have $3"; return 0; }
  "${FF[@]}" -i "$1" -an -filter_complex "[0:v]split=2[a][b];[a]$(dt "$2")[t];[b]$DIFF,$(dt "$2, frame difference x8")[d];[t][d]vstack=inputs=2" \
    -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -r 24 -f mp4 "$3.tmp" && mv "$3.tmp" "$3" && echo "made $3"
}
step=$1; shift
case "$step" in
  export)
    for l in "$@"; do
      for y in "$R/out/$l/$l"-*.yuv; do
        [ -s "$y" ] || continue
        n=$(basename "$y" .yuv)
        enc "$y" "$CL/$n.mp4" veryfast 17 || exit 1
        withdiff "$CL/$n.mp4" "$n raw export" "$CL/$n-diff.mp4" || exit 1
      done
    done ;;
  pair)
    a=$CL/$1-$3.mp4 b=$CL/$2-$3.mp4 out=$PR/pair-$1-$2-$3.mp4 la=${4:-$1} lb=${5:-$2}
    [ -s "$out" ] && { echo "have $out"; exit 0; }
    "${FF[@]}" -i "$a" -i "$b" -an -filter_complex "
[0:v]split=2[a0][a1];[1:v]split=2[b0][b1];
[a0]scale=640:366:flags=lanczos,$(dt "$la $3")[ta];[b0]scale=640:366:flags=lanczos,$(dt "$lb $3")[tb];
[a1]$DIFF,scale=640:366:flags=lanczos,$(dt "$la, frame difference x8")[da];
[b1]$DIFF,scale=640:366:flags=lanczos,$(dt "$lb, frame difference x8")[db];
[ta][tb]hstack=inputs=2[t];[da][db]hstack=inputs=2[d];[t][d]vstack=inputs=2:shortest=1" \
      -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -r 24 -f mp4 "$out.tmp" && mv "$out.tmp" "$out" \
      && echo "made $out $(stat -c %s "$out") bytes" ;;
  encode)
    y=$R/out/$1/$1-$2.yuv
    enc "$y" "$EN/$1-$2-nov.mp4" ultrafast 20 || exit 1
    enc "$y" "$EN/$1-$2-now.mp4" veryfast 17 "hqdn3d=0.0001:0.0001:6:4.5" || exit 1
    withdiff "$EN/$1-$2-nov.mp4" "November stream encode (ultrafast crf 20)" "$EN/$1-$2-nov-diff.mp4" || exit 1
    withdiff "$EN/$1-$2-now.mp4" "served today (hqdn3d, veryfast crf 17)" "$EN/$1-$2-now-diff.mp4" ;;
  *) echo "usage: post1443.sh export <label>... | pair <A> <B> <token> [<label A> <label B>] | encode <label> <token>"; exit 2 ;;
esac
