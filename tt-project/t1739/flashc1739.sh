#!/bin/bash
# flashc1739.sh: the Flash text rows of task 1739 on yyz2-c21u08 (order of 03:07 PST 12-13): stock (task 1712's
# job1712.sh, unchanged) and the arm 'first forward dense, forwards 2-6 sparse, tau 1.25' (task 1736's sol5d1
# switches; job1739c.sh, drive1739c.py) in one lock hold of at most 570 s: same plan (warm-up, seed 44 again, seeds
# 45 46 47), same prompt, same noise. On yyz2-c21u08, not yyz2-d35u02: that box is held by Quad's soak (ledger 9894).
# Seed-44 twins by bytes: stock against task 1712's record (not equal: the chain stops), the arm against task 1736's
# record on the later tree a03c58046a92 (not equal: said in TWIN-t1739fa-served, its rows are read with that caveat).
# Then, once chain1739 has fetched its clips: frames packed on the lane, fetched, the one encode (ruleB1712.sh),
# line C against Console's clip of the same seed (lineC1739.sh), the arm against stock, PSNR/PCC, pairs, scoring list.
# The helper functions are chain1739.sh's (job, cpujob, fetch, calm, twins, devfail, collect), read from that file.
# No reset, no kill by name. Started by: ttp detach --idle-ok "<why>" flashc1739 -- bash tt-project/t1739/flashc1739.sh
source <(sed -n '16,/^say "chain1739 starts/p' /home/smarton/fasth3/tt-metal/tt-project/t1739/chain1739.sh | sed '$d')
C=$D/chainF; LOG=$C/chain.log; mkdir -p $C $D/pairs $D/vb || exit 2
DEADLINE=$(( $(date +%s) + 8 * 3600 ))
RD=$P/state/runs/6917
[ -e $D/chain/QUAD-FIRST ] && cp -n $D/chain/QUAD-FIRST $C/
ARMENV=served-sol5d1-2714361fe8e8-a29b7b89691c.env
PL=wmos-n243-f6-t-s44,mos-n243-f6-t-s44,mos-n243-f6-t-s45,mos-n243-f6-t-s46,mos-n243-f6-t-s47
E=$D/enc; M=$D/measures; PY=$R/python_env/bin/python
say "flashc1739 starts (pid $$)"
[ -e $C/DONE ] && { say "done before"; exit 0; }
rm -f $C/STOPPED

# 1. the arm's files into FastH3's folder on the lane (CPU lock; nothing else is touched)
if [ ! -e $C/STAGED ]; then
  for i in 1 2 3; do
    ttp lock --cpu --timeout 900 $BOX -- rsync -a -e "$RSH" $P/t1739/job1739c.sh $P/t1739/drive1739c.py $BOX:$T/t1712/ >> $D/joblogs/stagefa.log 2>&1 &&
    ttp lock --cpu --timeout 900 $BOX -- rsync -a -e "$RSH" $P/t1739/t1739-sol5d1-served.env.add $BOX:$T/t1712/tasks/ >> $D/joblogs/stagefa.log 2>&1 && break
    sleep 60
  done
  cpujob stagefa2 "cd $T/t1712 && chmod +x job1739c.sh && cat tasks/$SERVED tasks/t1739-sol5d1-served.env.add > tasks/$ARMENV && sha256sum job1739c.sh drive1739c.py tasks/$ARMENV && echo STAGED-OK"
  grep -aq STAGED-OK $D/joblogs/stagefa2.log || stopped "the arm's files could not be staged on $BOX (see $D/joblogs/stagefa.log and stagefa2.log)"
  now > $C/STAGED; say "arm files staged"
fi

# 2. the device jobs: stock, then the arm with the seconds that are left, in one lock hold; a hold that ends 7 is sent again
i=0; n6=0
while [ ! -e $C/JOBS_DONE ] && [ $i -lt 5 ]; do i=$((i+1))
  calm; tag=c1739fl$i-$(date +%H%M%S)
  job $tag "Flash text, stock and the Sol arm, seed 44 again and seeds 45 46 47" "[ -e $T/READY ] && [ ! -e $T/HOLD ] || exit 75; t0=\$(date +%s); $T/t1712/job1712.sh flash ${tag}s 560 t1739fl-served $PL $SERVED flash; r1=\$?; left=\$((560-(\$(date +%s)-t0))); r2=7; if [ \$r1 -eq 0 ] && [ \$left -ge 150 ]; then $T/t1712/job1739c.sh flash ${tag}a \$left t1739fa-served $PL $ARMENV flash; r2=\$?; fi; echo RC1739 \$r1 \$r2 left \$left; [ \$r1 -ne 0 ] && exit \$r1; exit \$r2"; rc=$?
  echo "$tag stock+arm $rc $(grep -a '^RC1739' $D/joblogs/$tag.log | tail -n 1)" >> $C/RCS
  s1=$(grep -aoE "end ${tag}s after [0-9]+ s" $D/joblogs/$tag.log | tail -n 1 | grep -oE '[0-9]+ s$' | grep -oE '[0-9]+')
  if grep -aqE "end ${tag}a after [0-9]+ s" $D/joblogs/$tag.log && [ -n "${s1:-}" ] && [ "$s1" -gt 0 ]; then
    $P/harness/bin/fasth3-box-hours add $BOX 1739 $s1 "Flash text stock (${tag}s, same lock hold as the arm)" >> $C/note.log 2>&1
  fi
  fetch t1739fl-served; fetch t1739fa-served
  if [ $rc -eq 4 ] || { [ $rc -ne 0 ] && [ $rc -ne 7 ] && [ $rc -ne 76 ] && [ $rc -ne 75 ] && [ $rc -ne 255 ] && devfail $tag; }; then
    ttp note --to Quad --urgent "FastH3 task 1739 on yyz2-c21u08: job $tag ended $rc and its log reads like a device that did not open or answer ($(grep -aiE 'fewer than 32|open|unreadable|ARC|Timed out|hang' $D/joblogs/$tag.log | head -n 1 | cut -c1-200)). We stopped our chain there and reset nothing; the log is on the project host at $D/joblogs/$tag.log. [Authored by AI]" >> $C/note.log 2>&1
    stopped "job $tag ended $rc like a device that did not open or answer; urgent note sent to Quad, no reset by us"
  fi
  twins t1739fl-served || stopped "Flash text stock, seed 44: not equal by bytes with task 1712's record ($C/TWIN-t1739fl-served); no row counts"
  case $rc in
    0) if [ "$(timed t1739fl-served)" -ge 4 ] && [ "$(timed t1739fa-served)" -ge 4 ]; then now > $C/JOBS_DONE; else say "$tag: rc 0 but clips are missing, sent again"; fi ;;
    7|75|255) say "$tag: rc $rc, sent again" ;;
    6) n6=$((n6+1)); [ $n6 -ge 2 ] && stopped "job $tag failed twice (rc 6): $(tail -n 20 $D/joblogs/$tag.log | grep -aiE 'error|refus|Traceback|FAILED' | head -n 1 | cut -c1-200)" ;;
    *) stopped "job $tag ended $rc: $(grep -aiE 'error|refus|Traceback|FAILED' $D/joblogs/$tag.log | head -n 1 | cut -c1-200) (log $D/joblogs/$tag.log)" ;;
  esac
done
[ -e $C/JOBS_DONE ] || stopped "the Flash jobs did not finish in 5 sends (see $C/RCS)"
python3 -I $P/t1739/twin.py $D/outC/t1739fa-served/results.jsonl t1739fa-served $P/t1739/twinsA.txt > $C/TWIN-t1739fa-served 2>&1
echo "arm twin against task 1736's record on tree a03c58046a92: rc $? (0 equal by bytes, 1 not equal)" >> $C/TWIN-t1739fa-served
say "device jobs done: stock $(timed t1739fl-served) and arm $(timed t1739fa-served) timed clips; $(tail -n 1 $C/TWIN-t1739fa-served)"

# 3. frames: after chain1739's fetches (the link is slow and shared), then after its CPU steps
n=0; until grep -q "clips collected\|chain stops" $D/chain/chain.log 2>/dev/null || [ -e $RD/chain1739.rc ]; do n=$((n+1)); [ $n -gt 300 ] && break; sleep 60; done
collect fl; collect fa
n=0; until [ -e $RD/chain1739.rc ] || [ -e $D/chain/DONE ] || [ -e $D/chain/STOPPED ]; do n=$((n+1)); [ $n -gt 240 ] && break; sleep 60; done

# 4. the one encode, line C against Console and the arm against stock, PSNR/PCC, pairs
cd $R || exit 2
for m in fl fa; do
  [ -e $D/outB/$m/done ] || { say "$m: no collected clips"; continue; }
  clips=$(python3 -I $P/t1739/tclips.py $D/outB/$m/results.jsonl)
  A1712_D=$D bash $P/t1712/ruleB1712.sh $m $clips >> $C/finish.log 2>&1; say "encode $m rc $?"
done
L=$C/lineC.list; : > $L; : > $M/psnr-fa-vs-fl.jsonl
F=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
for s in 44 45 46 47; do
  k=$D/console/enc/ttc-lx-mos-t-s$s.mp4; [ $s -eq 44 ] && k=/home/smarton/fasth3/data/console-lines/enc/ttc-lx-mos-t-s44.mp4
  st=$E/t1739fl-served-mos-n243-f6-t-s$s.mp4; ar=$E/t1739fa-served-mos-n243-f6-t-s$s.mp4
  hf=$E/t1739hf-served-hmos-n243-f8-t-s$s.mp4; lx=$E/t1739lx-served-lmos-n243-f4-t-s$s.mp4
  if [ -s $k ]; then
    [ -s $st ] && echo "stockt-vs-ttc-s$s $k $st" >> $L
    [ -s $ar ] && echo "sol5d1t-vs-ttc-s$s $k $ar" >> $L
    [ $s -ne 44 ] && [ -s $hf ] && echo "hft-vs-ttc-s$s $k $hf" >> $L
    [ $s -ne 44 ] && [ -s $lx ] && echo "lxt-vs-ttc-s$s $k $lx" >> $L
  fi
  [ -s $st ] && [ -s $ar ] || continue
  echo "sol5d1t-vs-stockt-s$s $st $ar" >> $L
  a=$D/outB/fl/frames/t1739fl-served-mos-n243-f6-t-s$s.yuv; b=$D/outB/fa/frames/t1739fa-served-mos-n243-f6-t-s$s.yuv
  [ -s $a ] && [ -s $b ] && $CPU $PY -I $P/t1739/psnr1739.py $s $a $b >> $M/psnr-fa-vs-fl.jsonl 2>> $C/finish.log
  o=$D/pairs/flash-text-s$s-stock-left-arm-right.mp4
  [ -s $o ] || $CPU ffmpeg -nostdin -loglevel error -y -i $st -i $ar -filter_complex "[0:v]drawtext=fontfile=$F:text='stock Flash seed $s':x=24:y=24:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6[a];[1:v]drawtext=fontfile=$F:text='arm sparse 2-6 tau 1.25 seed $s':x=24:y=24:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6[b];[a][b]hstack,scale=1280:-2[v]" -map "[v]" -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -threads 4 $o 2>> $C/finish.log
done
bash $P/t1739/lineC1739.sh $L >> $C/finish.log 2>&1; say "line C rc $?"
now > $C/MEASURED

# 5. VBench (three fast dimensions) of both arms through fasth3-score only; exit 75 = no route now
: > $D/scoreF.list
for c in $E/t1739f[la]-served-*-s4[4567].mp4; do [ -s "$c" ] || continue; n=$(basename $c .mp4)
  echo "$c $n subject_consistency,background_consistency,imaging_quality $D/vb/$n.log" >> $D/scoreF.list
done
[ -s $D/scoreF.list ] && { $P/harness/bin/fasth3-score --list $D/scoreF.list >> $D/scoreF.log 2>&1; echo $? > $D/SCOREF_RC; }
now > $C/DONE
say "flashc1739 done (score rc $(cat $D/SCOREF_RC 2>/dev/null))"
