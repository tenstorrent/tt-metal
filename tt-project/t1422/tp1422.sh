#!/bin/bash
# tp1422.sh: task #1422, the coordinator's order of 08:07 PST 12-07: the bisect's pick bs (the SDPA matmul alone at
# HiFi2, set at load) on the shape serving runs for ErosMax start-picture and text jobs: two passes, 8 LCM forwards
# at 896x512, the learned upscaler, 3 LCM forwards at 1344x768 (serving github/main ltx_server/h3.py TWO_PASS_ENV,
# TWO_PASS_FORWARDS = 8; a start-picture job sends MINIMAX_H3_PROMPT_KEYFRAMES=0). 10 s 1344x768.
#   tpbs   label bs:  hedgehog start picture (ex4s) seeds 44, 42, 43, then the motion scene mo as a text job
#          (mot: the tracking shot along shopfronts) seed 44; seeds 42 and 43 of it if the job has time
#   tpsrv  label srv: the motion scene's own as-served clips from the same noise (none is on disk)
# S of the hedgehog is not rendered again: task #1431's as-served clips of blx04 job 537 (same tree 74d30a3909cd,
# same load switches and upscaler file; lossless frames in /home/smarton/fasth3/data/t1431/out/v1t, read only) are
# exported here with this task's one encode, and used only where start-noise sha256 and request keys equal mine
# (tpsum1422.py prints that check). Then the CPU post step: raw export and diff video of every clip, the rows of
# RULE-addendum-twopass.txt (T1-T5), 2x crops, the summary tp/ROWS.txt, and log/mat-tp.done, which wakes the task
# (probe1422.sh). A comparison only: it lands nothing.
#   ttp detach tp1422 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1422/tp1422.sh
#   bash tp1422.sh post    the CPU post step alone (idempotent; run again whenever more clips exist)
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1422; R=/home/smarton/fasth3/private/fast-vs-full
DD=/home/smarton/fasth3/data/t1422; O=$DD/out; FR=$DD/frames; S31=/home/smarton/fasth3/data/t1431/out/v1t
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu; M5=$T/t1345/measure1345.py
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; SC=/home/smarton/fasth3/private/sharp-chili
TP=$R/tp; HP=ex4s-10-f8-2p; MP=mot-10-f8-2p
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
mkdir -p $TP/pf $TP/bgkept $TP/stills $R/log $R/crops $D/tmp
now() { TZ=America/Los_Angeles date '+%F %T %Z'; }
log() { echo "$(now) $*" >> $TP/post.log; }
said() { ttp progress report result --key "tp.$1" "$2" >> $TP/post.log 2>&1 || true; }

if [ "${1:-}" != post ]; then
  rm -f $D/tpbs.done $D/tpsrv.done
  ( bash $D/chain1422.sh tpbs bs $HP-s44,$HP-s42,$HP-s43,$MP-s44 $MP-s42,$MP-s43 2 || true ) & A=$!
  ( bash $D/chain1422.sh tpsrv srv $MP-s44 $MP-s42,$MP-s43 1 || true ) & B=$!
  wait $A $B
fi

exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
exec 9>> $R/log/tp.lock; flock 9    # one post run at a time
exp() {  # exp <lossless yuv>: the one export (raw x264 veryfast crf 17 mbtree=0, no sharpen) and its diff video
  local n c; n=$(basename "$1" .yuv); c=$R/clips/$n-raw.mp4
  [ -s "$1" ] || return 1
  if [ ! -s $c ]; then
    "$CPU" "$PY" -I "$M5" export "$1" $FR/ex4-first.png $R/clips --arms raw >> $TP/export.log 2>&1 </dev/null || { log "FAILED export $n"; return 1; }
    log "exported $n"
  fi
  if [ ! -s $R/clips/$n-diff.mp4 ]; then
    "$CPU" ffmpeg -v error -y -threads 4 -i $c -vf "$DIFF" $X264 -an $D/tmp/$n-diff.mp4 </dev/null 2>> $TP/err.log \
      && mv $D/tmp/$n-diff.mp4 $R/clips/$n-diff.mp4 || log "FAILED diff $n"
  fi
}
H=(); HY=(); M=()
for s in 44 42 43; do
  exp $S31/v1t-$HP-s$s.yuv && { H+=(v1t-$HP-s$s); HY+=($S31/v1t-$HP-s$s.yuv); }
  exp $O/bs/bs-$HP-s$s.yuv && { H+=(bs-$HP-s$s); HY+=($O/bs/bs-$HP-s$s.yuv); }
  for l in srv bs; do exp $O/$l/$l-$MP-s$s.yuv && M+=($l-$MP-s$s); done
done
said exports "raw exports and diff videos: hedgehog ${H[*]:-none}; motion ${M[*]:-none}"
have() { [ -s "$R/clips/$1-raw.mp4" ]; }
clip() { echo "$R/clips/$1-raw.mp4"; }

# ---- hedgehog: sign / leaves / still flicker (method.py), fur flicker + detail + luma at frames (measure1345 rows),
#      thin lines band c (crisp.py version 2) with the dip row (series.py + dip1422.py), head dip D on lossless frames
if [ ${#H[@]} -gt 0 ]; then
  hc=(); la=(); for n in "${H[@]}"; do hc+=("$(clip $n)"); la+=("$n=$(clip $n)"); done
  "$CPU" "$PY" -I $CHAT/method.py $PIC $TP/method.json "${hc[@]}" > $TP/method.txt.tmp 2>> $TP/err.log </dev/null && mv $TP/method.txt.tmp $TP/method.txt || log "FAILED method hedgehog"
  for n in "${H[@]}"; do
    o=$TP/pf/$n.txt
    [ -s $o ] || { env BOX=100,330,320,240 MARGIN=16 FRAMES=0,1,2,3,4,5,6,8,10,12,16,24,48,120 "$CPU" "$PY" -I "$M5" rows $PIC "$(clip $n)" > $o.tmp 2>> $TP/err.log </dev/null && mv $o.tmp $o || log "FAILED pf $n"; }
  done
  rm -f $TP/crisp.jsonl
  bash $D/crisp1422.sh $TP/crisp.jsonl "${H[@]}" >> $TP/crisp.log 2>&1 </dev/null || log "FAILED crisp"
  for w in eyes:310,395,140,70 head:250,328,200,72; do
    o=$TP/series-${w%%:*}.txt
    env FRS=0-240 QUILL=${w#*:} "$CPU" "$PY" -I $SC/series.py $PIC "${la[@]}" > $o.tmp 2>> $TP/err.log </dev/null && mv $o.tmp $o || log "FAILED series $w"
    [ -s $o ] && "$PY" -I $D/dip1422.py $o $TP/dipf-${w%%:*}- > $TP/dip-${w%%:*}.txt 2>> $TP/err.log
  done
  "$CPU" "$PY" -I $D/tpdip1422.py $FR/ex4-first.png "${HY[@]}" > $TP/hd.jsonl.tmp 2>> $TP/err.log </dev/null && mv $TP/hd.jsonl.tmp $TP/hd.jsonl || log "FAILED head dip"
  said hedgehog "hedgehog rows of ${#H[@]} clips: flicker, fur detail, luma, band c, dip row, head dip D"
  for s in 44 42 43; do
    have v1t-$HP-s$s && have bs-$HP-s$s || continue
    for w in fur:100,330,320,240:8,24,120 sign:1150,300,192,192:8,24,120 eyes:310,395,140,70:8,24,120 head:240,328,224,208:0,4,8,12; do
      IFS=: read -r wn wb wf <<< "$w"
      [ -s $R/crops/tp-$wn-s$s.jpg ] || env CROP_FRAMES=$wf BOX=$wb ZOOM=2 "$CPU" "$PY" -I "$M5" crops $FR/ex4-first.png $R/crops/tp-$wn-s$s.jpg \
        "as served 8+3=$(clip v1t-$HP-s$s)" "bs 8+3=$(clip bs-$HP-s$s)" >> $TP/crops.log 2>&1 </dev/null || log "FAILED crops $wn s$s"
    done
  done
fi

# ---- motion scene: kept_min (bgkept.py), bgstab bs against S a seed, still flicker (method.py, shown), stills, crops
if [ ${#M[@]} -gt 0 ]; then
  mc=(); for n in "${M[@]}"; do mc+=("$(clip $n)"); done
  "$CPU" "$PY" -I $CHAT/method.py $PIC $TP/method-mot.json "${mc[@]}" > $TP/method-mot.txt.tmp 2>> $TP/err.log </dev/null && mv $TP/method-mot.txt.tmp $TP/method-mot.txt || log "FAILED method motion"
  for n in "${M[@]}"; do
    o=$TP/bgkept/$n.json
    [ -s $o ] || { r=$("$CPU" "$PY" -I $CHAT/bgkept.py "$(clip $n)" </dev/null 2>> $TP/err.log | tail -1); case "$r" in \{*) echo "$r" > $o ;; *) log "FAILED bgkept $n" ;; esac; }
    for f in 24 120 200; do
      [ -s $TP/stills/$n-f$f.jpg ] || "$CPU" ffmpeg -v error -y -i "$(clip $n)" -vf "select=eq(n\,$f),scale=672:384" -frames:v 1 -q:v 3 $TP/stills/$n-f$f.jpg </dev/null 2>> $TP/err.log || log "FAILED still $n $f"
    done
  done
  P=$D/tmp/bgstab-tp.pairs; : > $P
  for s in 44 42 43; do
    have srv-$MP-s$s && have bs-$MP-s$s && echo "bs-vs-S-s$s $(clip srv-$MP-s$s) $(clip bs-$MP-s$s)" >> $P
  done
  if [ -s $P ]; then
    rm -f $TP/bgstab.jsonl
    ( cd /home/smarton/fasth3/tt-metal && "$CPU" "$PY" "$T/t990/bgstab.py" --pairs $P --out $TP/bgstab.jsonl --viz $R/crops/bgstab-tp ) >> $TP/bgstab.log 2>&1 </dev/null || log "FAILED bgstab"
    for s in 44 42 43; do
      have srv-$MP-s$s && have bs-$MP-s$s || continue
      for w in mid:472,234,400,300 left:60,120,400,300 right:884,120,400,300; do
        [ -s $R/crops/tp-mot-${w%%:*}-s$s.jpg ] || env CROP_FRAMES=8,24,120,200 BOX=${w#*:} ZOOM=2 "$CPU" "$PY" -I "$M5" crops $FR/ex4-first.png $R/crops/tp-mot-${w%%:*}-s$s.jpg \
          "as served 8+3=$(clip srv-$MP-s$s)" "bs 8+3=$(clip bs-$MP-s$s)" >> $TP/crops.log 2>&1 </dev/null || log "FAILED crops mot $w s$s"
      done
    done
  fi
  said motion "motion rows of ${#M[@]} clips: kept_min, bgstab pairs $(grep -c . $P), still flicker, stills, crops"
fi
"$PY" -I $D/tpsum1422.py > $TP/ROWS.txt.tmp 2>> $TP/err.log && mv $TP/ROWS.txt.tmp $TP/ROWS.txt || log "FAILED summary"
if [ "${1:-}" != post ]; then
  echo "tpbs=$(cat $D/tpbs.done 2>/dev/null) tpsrv=$(cat $D/tpsrv.done 2>/dev/null) hedgehog=${#H[@]} motion=${#M[@]} $(now)" > $R/log/mat-tp.done
fi
log "post step ended: hedgehog ${#H[@]} motion ${#M[@]}"
