#!/bin/bash
# zoom1064.sh: step 2's "zoom" arm (task 1064, CPU only, no render).
# Chili's same-seed clips are other compositions with the hedgehog larger in the frame (AI look on stills: about 1.3
# times ours at seed 42, about 1.15 at seed 43). This arm enlarges our lossless control by 1.15 and by 1.30 (crop,
# then Lanczos back to 1344x768, the middle of the fur window kept in place), so our fur is as coarse in pixels as
# a closer framing would draw it. Less detail by construction: it is the control's picture, enlarged.
#   zoom1064.sh build    the 4 clips (x264 qp 0), one fasth3-cpu call
#   zoom1064.sh          build, then (after emu1064 has ended, so this task scores one clip at a time) score them
# export: x264 qp 0 (lossless), no sharpen. Attention: the control's frames (all dense, exact math).
set -u
R=/home/smarton/fasth3/tt-metal; PY=$R/python_env/bin/python; D=/home/smarton/fasth3/data/t1064; T=$R/tt-project/t1064
C=$R/tt-project/harness/bin/fasth3-cpu; S=$R/tt-project/harness/bin/fasth3-score
EMU_RC=$R/tt-project/state/runs/3869/emu1064.rc
win() { [ "$1" = 42 ] && echo 330:510 || echo 300:492; }
say() { ttp progress report result --key "t1064-$1" "$2" || true; }
case "${1:-all}" in
build)
    for z in 115 130; do for s in 42 43; do
        o=$D/arms/zoom$z-s$s.mp4; [ -s "$o" ] && continue
        w=$(win $s); cx=$(( ${w%:*} + 64 )); cy=$(( ${w#*:} + 64 ))
        # crop size 1344/z x 768/z rounded to even; the crop's corner keeps the fur window's middle where it was
        cw=$(( 134400 / z / 2 * 2 )); chh=$(( 76800 / z / 2 * 2 ))
        x0=$(( (cx * (z - 100) / z) / 2 * 2 )); y0=$(( (cy * (z - 100) / z) / 2 * 2 ))
        /usr/bin/ffmpeg -v error -y -threads 4 -i "$D/arms/ctl-s$s.mp4" -vf "crop=$cw:$chh:$x0:$y0,scale=1344:768:flags=lanczos" \
            -c:v libx264 -preset veryfast -qp 0 -pix_fmt yuv420p -an "$D/arms/zoom$z-s$s.tmp.mp4" || exit 1
        mv "$D/arms/zoom$z-s$s.tmp.mp4" "$o"; echo "built zoom$z $s crop=$cw:$chh:$x0:$y0"
    done; done
    ;;
all)
    "$C" "$0" build || exit 1
    echo ZOOM-BUILT
    while [ ! -e "$EMU_RC" ]; do sleep 20; done
    tags=""; for z in 115 130; do for s in 42 43; do tags="$tags zoom$z-s$s=$D/arms/zoom$z-s$s.mp4@$(win $s)"; done; done
    FASTH3_SCORE_SLOW=1 "$S" --py "$T/score1064.py" "$D/zoom-tools.jsonl" $tags || exit 1
    "$C" "$PY" -I "$T/rhythm1064.py" measure "$D/zoom-rhythm.jsonl" "$D/zoom-series" $tags || exit 1
    say zoom "zoom arm (our control enlarged 1.15 and 1.30) built and scored, both seeds"
    echo ZOOM-DONE
    ;;
*) echo "usage: $0 [build]"; exit 2 ;;
esac
