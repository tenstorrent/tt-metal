#!/bin/bash
# Task #1445 (run 5345): the mechanical end of the port read, folded into the wait so that one wake reads one file.
# Waits for seq1445f.sh's end (state/runs/5336/seq1445f.rc: chains flashS5 and flashO4 with their post steps). When arm S
# at 10 s is measured (post-s5.rc) it posts those rows as measured, records progress on o569 and moves the wake bound.
# After the sequencer's end, on CPU only: arm S against arm O on the background-stability tool with arm O as the base,
# the whole-window shift and the first pass (luma PSNR and PCC) of the 10 s clips, then every row the verdict needs in
# post/FINAL.txt and final.rc. Last: the VBench list of arm S's stream clips on seeds 42/43 through fasth3-score (never
# on blx04; no row waits for it). Reads only; writes this task's data folder. No device, no model.
#   final1445.sh   (launched once with ttp detach --idle-ok)
cd /home/smarton/fasth3/tt-metal || exit 5
T=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1445; R=$D/post; L=$R/look/s56
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu; W=$D/scratch/twin
RC=$T/state/runs/5336/seq1445f.rc; SC1=$T/state/runs/5345/score1445c.rc
pst() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
log() { echo "[final] $(pst) $*"; }
c() { echo $R/clips/flash$1-$2-raw.mp4; }
rows() { grep -E "^(clip|[A-Za-z0-9]+ ($1) s4[234] n243)" $R/ROWS.txt | cut -c1-215; }

score2=0
score2() {  # the second VBench list: arm S's stream clips on seeds 42/43, once, after the first list ended
    [ $score2 = 0 ] && [ -e $D/post-s5.rc ] && [ -e $SC1 ] || return 0
    local f=$R/vb/list-port2.txt; : > $f
    for s in 42 43; do
        local k=ex4s-n243-f6-e-s$s
        [ -s $(c S $k) ] && echo "$(c S $k) flashS-$k subject_consistency,background_consistency,imaging_quality $R/vb/flashS-$k.fast.log" >> $f
    done
    score2=1
    [ -s $f ] || return 0
    log "second VBench list goes to fasth3-score: $(wc -l < $f) rows"
    ( $T/harness/bin/fasth3-score --list $f > $R/vb/list-port2.out 2>&1; echo $? > $R/vb/list-port2.rc ) &
}

mkdir -p $R/log $R/tmp $R/vb $L
end=$(( $(date +%s) + 14400 )); told=0
while [ ! -e $RC ] && [ "$(date +%s)" -lt $end ]; do
    if [ $told = 0 ] && [ -e $D/post-s5.rc ]; then
        told=1
        r=$(grep -E "^(S6|served8) +ex4s e s4[23] n243" $R/ROWS.txt | cut -c1-215 | tr -s ' ' | tr '\n' '|')
        $T/harness/bin/ttp note "ROWS flash port S 10 s as measured, not yet judged ($(pst), written by final1445.sh): arm S on the land head, stream request, seeds 42/43 beside served 8-step. Columns: text leaves pulse held% furfl fur8 fur24 fur120 Y0 Y8 Y24 Y120 step kept pFirst pLast. ${r:0:600} The read by RULE.txt follows when chain flashO4 (arm O) has ended. Table: $R/ROWS.txt. Data folder: $(timeout 90 du -sh $D 2>/dev/null | cut -f1)." > /dev/null 2>&1
        $T/harness/bin/ttp obligation progress o569 "$(pst): arm S at 10 s on seeds 42/43 is measured (post step rc $(cat $D/post-s5.rc)): rows 'S6 ex4s e s42 n243' and 's43' in $R/ROWS.txt; chain flashO4 (arm O) follows" > /dev/null 2>&1 \
            && { echo $(( $(date +%s) + 6900 )) > $D/wake/bound.tmp; mv $D/wake/bound.tmp $D/wake/bound; }
        log "arm S at 10 s measured: rows posted, progress recorded"
    fi
    score2
    sleep 30
done
score2
log "sequencer rc $(cat $RC 2>/dev/null || echo none)"

# arm S against arm O as the base, on the background-stability tool (the tracking shot is the pair that counts)
P=$R/tmp/bg-SvO.pairs; : > $P; rm -f $R/tmp/bg-SvO.jsonl
for k in mos-n243-f6-t-s44 mos-n243-f6-t-s42 mos-n243-f6-t-s43 ex4s-n243-f6-e-s44 ex4s-n243-f6-e-s42 ex4s-n243-f6-e-s43; do
    [ -s $(c O $k) ] && [ -s $(c S $k) ] && echo "$k:SvO $(c O $k) $(c S $k)" >> $P
done
if [ -s $P ]; then
    "$CPU" "$PY" $T/t990/bgstab.py --pairs $P --out $R/tmp/bg-SvO.jsonl --viz $R/bgviz > /dev/null 2>> $R/log/bg.err < /dev/null \
        && python3 $T/t1429/bgrows.py $R/tmp/bg-SvO.jsonl > $R/BG-SvO.txt || log "FAILED bg SvO"
fi

# whole-window shift of the 10 s stream clips (sign-text and leaves windows)
for a in S O A; do for s in 44 42 43; do
    cl=$(c $a ex4s-n243-f6-e-s$s); [ -s $cl ] || continue
    [ -s $L/shift10-$a-s$s.jsonl ] || "$CPU" "$PY" -I $W/shift.py $cl > $L/shift10-$a-s$s.jsonl 2> $L/shift10-$a-s$s.err < /dev/null
done; done

# first pass between arms of the same weights and noise: luma PSNR (ffmpeg) and PCC (pcc.py)
fp() {  # fp <label> <clip a> <clip b>
    [ -s $2 ] && [ -s $3 ] || return 0
    [ -s $L/fp-$1.txt ] && return 0
    { "$CPU" ffmpeg -nostdin -v info -i $2 -i $3 -lavfi psnr -f null - 2>&1 | grep -o "PSNR y:[0-9.a-z]*.*" | cut -c1-120
      "$CPU" "$PY" $L/pcc.py $2 $3 "$1" 2> /dev/null < /dev/null | cut -c1-300; } > $L/fp-$1.tmp; mv $L/fp-$1.tmp $L/fp-$1.txt
}
for s in 42 43; do
    fp S-O-e-s$s $(c S ex4s-n243-f6-e-s$s) $(c O ex4s-n243-f6-e-s$s)
    fp O-A-e-s$s $(c O ex4s-n243-f6-e-s$s) $(c A ex4s-n243-f6-e-s$s)
done
fp S-O-t-s44 $(c S mos-n243-f6-t-s44) $(c O mos-n243-f6-t-s44)
fp O-A-t-s44 $(c O mos-n243-f6-t-s44) $(c A mos-n243-f6-t-s44)

{
    echo "FINAL rows of the port read (task #1445), written $(pst) by final1445.sh; sequencer rc $(cat $RC 2>/dev/null || echo none)"
    echo "== chains"
    tail -n 14 $T/state/runs/5336/seq1445f.log | cut -c1-230
    for f in flashS5 flashO4; do echo "$f: done=$(cat $T/t1445/$f.done 2>/dev/null) $(tail -n 1 $T/t1445/$f.results 2>/dev/null | cut -c1-200)"; done
    echo "post-s5.rc $(cat $D/post-s5.rc 2>/dev/null) post-o4.rc $(cat $D/post-o4.rc 2>/dev/null)"
    echo "== rows, stream request (first+last), 10 s"; rows "ex4s e"
    echo "== rows, start picture, 10 s"; rows "ex4s a" | tail -n +2
    echo "== rows, tracking shot, 10 s"; rows "mos t" | tail -n +2
    echo "== seconds"; grep -E "^flash[SO]-(ex4s|mos)-n243-f6" $R/ROWS.txt | cut -c1-200
    echo "== background-stability, arm S against arm O as the base (BG-SvO.txt)"; cut -c1-200 $R/BG-SvO.txt 2>/dev/null
    echo "== background-stability, each arm against served"
    for f in $R/BG-mos-n243-t-s4?-*.txt $R/BG-ex4s-n243-e-s4?-*.txt; do [ -s $f ] && echo "${f##*/}: $(tail -n +3 $f | cut -c1-140 | tr '\n' ';')"; done
    echo "== whole-window shift, 10 s stream clips"
    for a in S O A; do for s in 44 42 43; do
        [ -s $L/shift10-$a-s$s.jsonl ] && python3 $L/shiftrow.py "$a s$s" $L/shift10-$a-s$s.jsonl 2> /dev/null | cut -c1-230
    done; done
    echo "== first pass (luma PSNR, PCC)"
    for f in $L/fp-*.txt; do [ -s $f ] && { echo "${f##*/}:"; cat $f; }; done
    echo "== thin lines at the eyes (CRISP files, lines 3-6)"
    for f in $R/CRISP-ex4s-n243-e-s4?-*.txt; do [ -s $f ] && { echo "${f##*/}:"; sed -n '3,6p' $f | cut -c1-200; }; done
    echo "== pan hitch files"; ls $R | grep -i hitch | tr '\n' ' '; echo
    echo "== VBench lines on disk"
    grep -h "VB {" $R/vb/flash[SO]-*.log $R/vb/hff*.log 2> /dev/null | cut -c1-300
    echo "first list rc $(cat $SC1 2>/dev/null || echo 'not ended'); second list: $(cat $R/vb/list-port2.rc 2>/dev/null || echo 'not ended or not started')"
    echo "== newest crop sheets"; ls -t $R/crops | head -n 40 | tr '\n' ' '; echo
    echo "== data folder"; timeout 100 du -sh $D 2> /dev/null | cut -f1
} > $R/FINAL.tmp 2>&1
mv $R/FINAL.tmp $R/FINAL.txt
[ -e $RC ] && echo 0 > $D/final.rc.tmp || echo 3 > $D/final.rc.tmp
mv $D/final.rc.tmp $D/final.rc
log "FINAL.txt written; final.rc $(cat $D/final.rc)"
wait
log "end"
