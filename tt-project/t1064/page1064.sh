#!/bin/bash
# page1064.sh: playable copies, look.py sheets and background rows of step 2's arms (task 1064, CPU only, no render).
#   page1064.sh            all three parts, each as one fasth3-cpu call (one process at a time for this task)
#   page1064.sh copies     each arm's lossless clip re-encoded as the /v1 export (x264 ultrafast crf 20, no sharpen)
#                          into the page's clips/ (a browser does not play the lossless files); Chili's two files copied
#   page1064.sh sheets     the chat agent's look.py sheets: the fur window and a moving spine edge, per seed
# Writes only under the deliverable folder and /home/smarton/fasth3/data/t1064. Reads Chili's clips; changes none.
set -u
R=/home/smarton/fasth3/tt-metal; PY=$R/python_env/bin/python; D=/home/smarton/fasth3/data/t1064; T=$R/tt-project/t1064
C=$R/tt-project/harness/bin/fasth3-cpu; OUT=/home/smarton/fasth3/private/fine-noise/chili-pipeline; REF=/home/smarton/chat-run/ref
say() { ttp progress report result --key "t1064-$1" "$2" || true; }
case "${1:-all}" in
copies)
    mkdir -p "$OUT/clips" "$D/tmp"
    for f in "$D"/arms/*.mp4; do
        b=$(basename "$f")
        [ -s "$OUT/clips/$b" ] && continue
        /usr/bin/ffmpeg -v error -y -threads 4 -i "$f" -c:v libx264 -preset ultrafast -crf 20 -pix_fmt yuv420p -an "$D/tmp/$b" || exit 1
        mv "$D/tmp/$b" "$OUT/clips/$b"
    done
    for s in 42 43; do [ -s "$OUT/clips/chili-s$s.mp4" ] || cp "$REF/chili-slo-ex4-t2v-10s_$s.mp4" "$OUT/clips/chili-s$s.mp4" || exit 1; done
    ;;
sheets)
    mkdir -p "$OUT/sheets"; cd "$D" || exit 1
    a() { echo "$D/arms/$1-s$2.mp4"; }
    # fur: the 96x96 middle of each 128x128 fur window; edge: the window ghost1064.py pick chose on the control and on Chili
    for s in 42 43; do
        if [ $s = 42 ]; then cf=316:496; of=346:526; ce=336:192; oe=336:288; else cf=284:528; of=316:508; ce=336:192; oe=336:240; fi
        ch="$REF/chili-slo-ex4-t2v-10s_$s.mp4"
        [ -s "$OUT/sheets/fur-s$s.png" ] || "$PY" -I "$T/ghost1064.py" sheet "$OUT/sheets/fur-s$s.png" "chili=$ch:$cf" "ctl=$(a ctl $s):$of" \
            "soft=$(a soft $s):$of" "blend3=$(a blend3 $s):$of" "rt-blend=$(a rt-blend $s):$of" "rt-mi=$(a rt-mi $s):$of" \
            "ctl-grain=$(a ctl-grain $s):$of" "soft-grain=$(a soft-grain $s):$of" || exit 1
        [ -s "$OUT/sheets/edge-s$s.png" ] || "$PY" -I "$T/ghost1064.py" sheet "$OUT/sheets/edge-s$s.png" "chili=$ch:$ce" "ctl=$(a ctl $s):$oe" \
            "blend3=$(a blend3 $s):$oe" "rt-blend=$(a rt-blend $s):$oe" "rt-mi=$(a rt-mi $s):$oe" "soft=$(a soft $s):$oe" || exit 1
    done
    ;;
all)
    "$C" "$0" copies || exit 1
    echo COPIES-DONE; say copies "20 arm clips re-encoded as the /v1 export and Chili's 2 files copied into the page's clips/"
    "$C" "$0" sheets || exit 1
    echo SHEETS-DONE; say sheets "look.py sheets written: fur window and moving spine edge, both seeds (Chili, control, 5 arms)"
    # background rows: an arm against the dense full-size control of the same seed (the re-timed arms play other
    # moments of the clip at each frame number, so they do not pair)
    : > "$D/bg-pairs.txt"
    for arm in soft blend3; do for s in 42 43; do echo "$arm-s$s $D/arms/ctl-s$s.mp4 $D/arms/$arm-s$s.mp4" >> "$D/bg-pairs.txt"; done; done
    "$C" "$PY" -I "$R/tt-project/t990/bgstab.py" --pairs "$D/bg-pairs.txt" --out "$D/bg-rows.jsonl" > "$D/bg.log" 2>&1 || { echo "BG-FAILED rc=$?"; tail -5 "$D/bg.log"; exit 1; }
    say bg "background rows (t990/bgstab.py) of the soft and blend3 arms against the control, both seeds"
    echo PAGE-DONE
    ;;
*) echo "usage: $0 [copies|sheets]"; exit 2 ;;
esac
