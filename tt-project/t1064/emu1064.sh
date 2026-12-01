#!/bin/bash
# emu1064.sh: step 2 of task 1064 (CPU only): build the emulation arms from our two control clips' raw frames, then
# measure them. Builds, rhythm and PSNR through fasth3-cpu; the chat agent's tools through fasth3-score --py (one
# scoring process). Every clip is lossless x264 qp 0, no sharpen; Chili's rows are Chili's own files.
set -u
R=/home/smarton/fasth3/tt-metal; PY=$R/python_env/bin/python; D=/home/smarton/fasth3/data/t1064; T=$R/tt-project/t1064
C=$R/tt-project/harness/bin/fasth3-cpu; S=$R/tt-project/harness/bin/fasth3-score; SIGMA=0.58
REF=/home/smarton/chat-run/ref
win() { [ "$1" = 42 ] && echo 330:510 || echo 300:492; }
tags() { for a in "$@"; do for g in "" -grain; do for s in 42 43; do echo "$a$g-s$s=$D/arms/$a$g-s$s.mp4@$(win $s)"; done; done; done; }
say() { ttp progress report result --key "t1064-$1" "$2" || true; }

$C "$PY" -I $T/emulate1064.py build $SIGMA ctl soft blend3 rt-blend || exit 1
echo BUILT-FAST; say built-fast "t1064 step 2: arms ctl, soft, blend3, rt-blend built with and without grain, both seeds"
( FASTH3_SCORE_SLOW=1 $S --py $T/score1064.py $D/emu-tools.jsonl \
    "chili-s42=$REF/chili-slo-ex4-t2v-10s_42.mp4@300:480" "chili-s43=$REF/chili-slo-ex4-t2v-10s_43.mp4@268:512" \
    $(tags ctl soft blend3 rt-blend); echo "SCORE-FAST rc=$?" ) &
$C "$PY" -I $T/emulate1064.py build $SIGMA rt-mi || exit 1
echo BUILT-MI; say built-mi "t1064 step 2: arm rt-mi (ffmpeg minterpolate 2:3) built with and without grain, both seeds"
$C "$PY" -I $T/rhythm1064.py measure $D/emu-rhythm.jsonl $D/emu-series $(tags ctl soft blend3 rt-blend rt-mi) || exit 1
echo RHYTHM-DONE; say rhythm "t1064 step 2: rhythm and fur F / A of all 20 arm clips measured"
$C "$PY" -I $T/emulate1064.py psnr > $D/emu-psnr.txt || exit 1
wait
FASTH3_SCORE_SLOW=1 $S --py $T/score1064.py $D/emu-tools.jsonl $(tags rt-mi) || exit 1
say tools "t1064 step 2: the chat agent's measures of all 20 arm clips and Chili's two done"
echo EMU-DONE
