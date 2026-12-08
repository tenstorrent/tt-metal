#!/bin/bash
# Task #1465, the host-mix pair (decision of 19:50 PST 12-07): CPU-only post of job label flashm1, no device.
# Rule, fixed before the clips: /home/smarton/fasth3/private/flash/RULE-add-1465-hostmix.txt and its correction
# RULE-add-1465-hostmix-P2.txt. Arm D = 8-step HyperFlow as served (two-time mix on the device), arm H = the same
# pipeline with the mix on the host in float64 (clip name suffix -hm). P1 = hedgehog ex4 first+last, 243 frames,
# seed 44 (the judged pair); P2 = hedgehog ex4 start picture, 107 frames, seed 44 (the request of task 1420's CPU
# reference of the authors' code). Per pair: the start-noise check, the raw exports (the one export line), the
# |D - H| x8 video and the crop sheets, then the numbers. P2 is also read with task 1420's own scripts against its
# seed-44 reference (as S = arm D, as M = arm H). Every step is skipped when its output is there.
# Nothing is written outside /home/smarton/fasth3/data/t1465 (but the .aud.npy links beside this task's own frames).
set -o pipefail
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
PYREF=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; SC=/home/smarton/fasth3/private/sharp-chili
D=/home/smarton/fasth3/data/t1465; R=$D/postm; FR=/home/smarton/fasth3/data/t1445/frames
REF=/home/smarton/fasth3/data/t1420; REFDIR=$REF/ref-yyz2-d30u08-s44; REFCLIP=$REF/post-yyz2-d30u08-s44/ref-s44.mp4
label=${1:-flashm1}; O=$D/out/$label; F=$O/frames
BOX=100,330,320,240
RAW="-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24"
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
AMP='[0:v]format=gbrp[a];[1:v]format=gbrp[b];[a][b]blend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p $R/{clips,log,crops,tmp,steps,pf-fur,first,dark,ref} || exit 3
log() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a "$R/log/post.log"; }
tool() {  # tool <folder> <env> <script in chat-run> <clip>
    local o="$R/$1/$(basename "$4" .mp4).txt" pic="$PIC"
    [ -s "$o" ] && return 0
    case "$3" in first.py|cadence.py) pic= ;; esac
    env $2 "$CPU" "$PY" -I "$CHAT/$3" $pic "$4" > "$o.tmp" 2>> "$R/log/$1.err" </dev/null && mv "$o.tmp" "$o" || { log "FAILED $1 $4"; rm -f "$o.tmp"; }
}
sheet() {  # sheet <name> <x,y,w,h> <frames> NAME=clip ...
    local o=$R/crops/$1.jpg
    [ -s "$o" ] && return 0
    "$CPU" "$PY" -I "$SC/crops.py" "$R/tmp/$1.jpg" "$2" "$3" "${@:4}" >> "$R/log/crops.log" 2>&1 </dev/null && mv "$R/tmp/$1.jpg" "$o" && return 0
    log "FAILED crops $1"; return 1
}
pair() {  # pair <P1|P2> <plan token of arm D> <frames>
    local p=$1 tok=$2 fr=$3 d h dn hn y n c dh
    d=$(ls $F/*-$tok.yuv 2> /dev/null | head -1); h=$(ls $F/*-$tok-hm.yuv 2> /dev/null | head -1)
    [ -s "$d" ] && [ -s "$h" ] || { log "$p: not both clips of $tok (D '$d', H '$h')"; return 1; }
    dn=$(basename $d .yuv); hn=$(basename $h .yuv)
    if [ ! -s $R/NOISE-$p.txt ]; then
        ref=; [ $p = P2 ] && ref=$REF/noise-s44/noise.json
        python3 -I $T/t1465/hostmix1465.py noise $O/$dn.json $O/$hn.json $ref > $R/tmp/NOISE-$p.txt 2>> $R/log/rows.err && mv $R/tmp/NOISE-$p.txt $R/NOISE-$p.txt || log "FAILED noise $p"
    fi
    for y in $d $h; do
        n=$(basename $y .yuv); c=$R/clips/$n-raw.mp4
        [ -s $c ] || { "$CPU" ffmpeg -v error -y -threads 4 $RAW -i $y -an $X264 $R/tmp/$n-raw.mp4 </dev/null 2>> $R/log/ffmpeg.err && mv $R/tmp/$n-raw.mp4 $c || log "FAILED export $n"; }
    done
    dh=$R/clips/$p-DminusH-x8.mp4
    [ -s $dh ] || { "$CPU" ffmpeg -v error -y -threads 4 $RAW -i $d $RAW -i $h -filter_complex "$AMP" $X264 -an $R/tmp/$p-dh.mp4 </dev/null 2>> $R/log/ffmpeg.err && mv $R/tmp/$p-dh.mp4 $dh || log "FAILED difference video $p"; }
    extra=(); [ $p = P2 ] && extra=("ref=$REFCLIP")
    wins="head:$BOX quills:240,280,240,90 eyes:280,340,180,90 chest:280,480,180,110 sign:1150,300,192,192 leaves:0,270,192,192"
    # P3 (run 5515): the tracking shot has no start picture: the windows of post1465.sh's tracking-shot sheets, pair rows only
    [ $p != P3 ] || wins="centre:576,264,192,240 left:150,250,240,200 right:950,250,240,200 ground:500,560,300,160"
    for w in $wins; do
        sheet "$p-${w%%:*}" "${w#*:}" $fr "D=$R/clips/$dn-raw.mp4" "H=$R/clips/$hn-raw.mp4" "DminusHx8=$dh" "${extra[@]}"
    done
    [ -s $R/PAIR-$p.json ] || { "$CPU" "$PY" -I $T/t1465/hostmix1465.py pair $R/tmp/PAIR-$p.json $d $h $fr > $R/tmp/PAIR-$p.txt 2>> $R/log/rows.err </dev/null \
        && mv $R/tmp/PAIR-$p.txt $R/PAIR-$p.txt && mv $R/tmp/PAIR-$p.json $R/PAIR-$p.json || log "FAILED pair rows $p"; }
    [ $p != P3 ] || { log "measured $p ($dn, $hn)"; return 0; }
    for n in $dn $hn; do
        c=$R/clips/$n-raw.mp4
        tool pf-fur "BOX=$BOX MARGIN=16" perframe.py $c; tool first "T1419=1" first.py $c; tool dark "T1419=1" dark.py $c
    done
    if [ $p = P1 ]; then
        for n in $dn $hn; do
            [ -e "$F/$n.aud.npy" ] || ln -s "$n.audio.npy" "$F/$n.aud.npy"
            [ -s $R/steps/$n.json ] || { "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows $R/tmp/$n.steps.json $d $F/$n.yuv $FR/ex4-first.png $FR/ex4-last.png >> $R/log/steps.log 2>&1 </dev/null \
                && mv $R/tmp/$n.steps.json $R/steps/$n.json || log "FAILED steps $n"; }
        done
        [ -s $R/VERDICT-P1.txt ] || { python3 -I $T/t1465/hostmix1465.py verdict $R/PAIR-P1.json $R/steps/$dn.json $R/steps/$hn.json > $R/tmp/VERDICT-P1.txt 2>> $R/log/rows.err \
            && mv $R/tmp/VERDICT-P1.txt $R/VERDICT-P1.txt || log "FAILED verdict P1"; }
        if [ ! -s $R/CRISP-P1.txt ]; then
            rm -f $R/tmp/crisp-P1.jsonl
            "$CPU" "$PY" -I "$SC/crisp.py" "$PIC" $R/tmp/crisp-P1.jsonl "S=$R/clips/$dn-raw.mp4" "H=$R/clips/$hn-raw.mp4" >> $R/log/crisp.log 2>&1 </dev/null \
                && python3 $T/t1429/crisprows.py $R/tmp/crisp-P1.jsonl > $R/CRISP-P1.txt || log "FAILED crisp P1"
        fi
    else
        # against task 1420's seed-44 CPU reference, with its own scripts: before the encode (more, dcurve), then the
        # encoded rows of its rule (post1420.sh: arm S = D as served, arm M = H the host mix)
        [ -s $R/ref/more.txt ] || { "$CPU" "$PYREF" -I $T/t1420/more1420.py $R/ref/more.json $REFDIR/frames D=$d H=$h > $R/tmp/more.txt 2>> $R/log/ref.err </dev/null \
            && mv $R/tmp/more.txt $R/ref/more.txt || log "FAILED more1420"; }
        [ -s $R/ref/dcurve.txt ] || { "$CPU" "$PYREF" -I $T/t1420/dcurve1420.py $REFDIR/frames D=$d H=$h > $R/tmp/dcurve.txt 2>> $R/log/ref.err </dev/null \
            && mv $R/tmp/dcurve.txt $R/ref/dcurve.txt || log "FAILED dcurve1420"; }
        if [ ! -s $R/ref/ROWS-ref.txt ]; then
            ln -sf $R/clips/$dn-raw.mp4 $R/tmp/hfs-s44.mp4; ln -sf $R/clips/$hn-raw.mp4 $R/tmp/hfm-s44.mp4
            OUT=$R/ref REFDIR=$REFDIR REFCLIP=$REFCLIP bash $T/t1420/post1420.sh 44 hfs-s44=$R/tmp/hfs-s44.mp4 hfm-s44=$R/tmp/hfm-s44.mp4 >> $R/log/post1420.log 2>&1 </dev/null \
                && python3 -I $T/t1420/rows1420.py $R/ref > $R/tmp/ROWS-ref.txt 2>> $R/log/ref.err && mv $R/tmp/ROWS-ref.txt $R/ref/ROWS-ref.txt || log "FAILED post1420 rows"
        fi
    fi
    log "measured $p ($dn, $hn)"
}
log "post start: $label"
pair P1 hex4s-n243-f8-e-s44 8,24,120
pair P2 hex4s-n107-f8-a-s44 8,24,96
ls $F/*-hmos-n243-f8-t-s44-hm.yuv > /dev/null 2>&1 && pair P3 hmos-n243-f8-t-s44 8,24,60,120,180,235
log "post done: $label ($(ls $R/clips/*-raw.mp4 2>/dev/null | wc -l) clips, $(grep -c FAILED "$R/log/post.log") failed steps in the log)"
