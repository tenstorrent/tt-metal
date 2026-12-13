#!/bin/bash
# tailg1762.sh (task 1762, message id 5386: arm T3 = forwards 2-3 sparse, 1 and 4-6 dense, token -d3):
# tail1762.sh with another plan, label t1762df-served and state folder tailg1762 (tailf1762.sh with another plan and label t1762dg-served: T3, T2 and all dense from the same noise per clip, 9 clips x 3 arms, text then first+last). One device job on yyz2-c21u08:
# T2 (token -d2) on the library and doorstep prompts (st2, st3) x seeds 42 and 43, the all-dense clip (-d5) of each
# prompt on seed 42 (stock from the same job, for seconds), first+last (case ex4 of task 1736's clips) seeds 43 and 44
# as T2 and all dense. The cafe prompt and first+last seed 42 as T2 are job t1762dt1-174513's clips.
# Started by: ttp detach tailf1762 --idle-ok "waits on the yyz2-c21u08 lock" -- bash <this file>
# It does only this:
#  1. stage job1762t.sh, drive1762t.py and cases1762t.json into <lane>/t1762 under the CPU lock, checked by sha256.
#  2. the device hold (body 560 s, under the box's lock): before each send ttp occupancy, fasth3-warm-cover, READY
#     and no HOLD. A hold that ends 7, 75 or 255 is sent again (finished clips stay), four sends at most.
#  3. fetch the label's clips, records, rows and run.log into $D/out/t1762df-served/.
# No reset, no kill by name. Last stdout line and $C/DONE-LINE: TAIL1762 DONE rc=<last job's code>
# Exit: 0 done and fetched, 5 done and the fetch is not whole (start again: only the fetch runs), 1 stopped ($C/STOPPED).
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; K=$P/t1762
D=/home/smarton/fasth3/data/flash-still; C=$D/tailg1762; LOG=$C/chain.log
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; X=$T/t1762
ARMENV=served-sol5d1-3dba04a274bc-a29b7b89691c.env; L=t1762dg-served
PL=wst1s-n243-f6-t-s42,st1s-n243-f6-t-s42-d3,st1s-n243-f6-t-s42-d2,st1s-n243-f6-t-s42-d5,st1s-n243-f6-t-s43-d3,st1s-n243-f6-t-s43-d2,st1s-n243-f6-t-s43-d5,st2s-n243-f6-t-s42-d3,st2s-n243-f6-t-s42-d2,st2s-n243-f6-t-s42-d5,st2s-n243-f6-t-s43-d3,st2s-n243-f6-t-s43-d2,st2s-n243-f6-t-s43-d5,st3s-n243-f6-t-s42-d3,st3s-n243-f6-t-s42-d2,st3s-n243-f6-t-s42-d5,st3s-n243-f6-t-s43-d3,st3s-n243-f6-t-s43-d2,st3s-n243-f6-t-s43-d5,wex4s-n243-f6-e-s42,ex4s-n243-f6-e-s42-d3,ex4s-n243-f6-e-s42-d2,ex4s-n243-f6-e-s42-d5,ex4s-n243-f6-e-s43-d3,ex4s-n243-f6-e-s43-d2,ex4s-n243-f6-e-s43-d5,ex4s-n243-f6-e-s44-d3,ex4s-n243-f6-e-s44-d2,ex4s-n243-f6-e-s44-d5
KIT="job1762t.sh drive1762t.py cases1762t.json"
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
cd $R || exit 2
mkdir -p $C $D/joblogs $D/out/$L || exit 2
RC=none; CUR=
now(){ TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
say(){ echo "$(now) $*" | tee -a $LOG; }
whole(){ local k; for k in ${PL//,/ }; do [ -s $D/out/$L/$L-$k.mp4 ] || return 1; done; return 0; }
fetch(){ # fetch [mp4]: records, rows and logs of the label; with mp4 also the clips (files of the label folder only)
  local n=0; local inc=(--include='*.json' --include='*.jsonl' --include='run.log' --include='ROWS-FAILED' --include='ARM-sol5d1' --include='done' --include='stopped')
  [ "${1:-}" = mp4 ] && inc+=(--include='*.mp4')
  while [ $n -lt 3 ]; do
    nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$RSH" "${inc[@]}" --exclude='*' \
      $BOX:$X/out/$L/ $D/out/$L/ >> $LOG 2>&1 && return 0
    n=$((n+1)); sleep 20
  done
  say "fetch${1:+ with clips} failed"; return 1
}
finish(){ # finish <exit code> [why the chain stops]
  local ec=$1 why=${2:-}
  [ -n "$why" ] && { echo "$(now) $why" > $C/STOPPED; say "chain stops: $why"; }
  fetch mp4
  say "here: $(ls $D/out/$L/*.mp4 2>/dev/null | wc -l) clips of $(echo ${PL//,/ } | wc -w) in $D/out/$L"
  if [ $ec -eq 0 ]; then if whole; then now > $C/DONE; else ec=5; say "job done but a clip of the plan is not here: start again, only the fetch runs"; fi; fi
  echo "TAIL1762 DONE rc=$RC" > $C/DONE-LINE; echo "TAIL1762 DONE rc=$RC" | tee -a $LOG; exit $ec
}
on_signal(){ # a signal to the chain: the hold's job is told to stop by its own stop mode (by pid, its own body only)
  trap '' TERM INT HUP
  [ -n "$CUR" ] && timeout 40 $SSH $BOX "$X/job1762t.sh stop $CUR" >> $LOG 2>&1
  echo "$(now) a signal ended the chain${CUR:+ in hold $CUR (its job was told to stop)}" > $C/STOPPED
  echo "TAIL1762 DONE rc=$RC" > $C/DONE-LINE; echo "TAIL1762 DONE rc=$RC"; exit 143
}
pre(){ # the pre-submit checks: a live stream on the box (occupancy) or serving's warm-cover says not now: stay off
  local n=0 rc
  while :; do
    ttp occupancy $BOX --step test >> $LOG 2>&1; rc=$?
    [ $rc -ne 75 ] && { $P/harness/bin/fasth3-warm-cover $BOX >> $LOG 2>&1 || rc=75; }
    [ $rc -ne 75 ] && return 0
    n=$((n+1)); [ $n -ge 30 ] && return 75
    sleep 60
  done
}

say "tailg1762 starts (pid $$)"
if [ -e $C/DONE ]; then say "done before"; cat $C/DONE-LINE; exit 0; fi
rm -f $C/STOPPED $C/DONE-LINE
trap on_signal TERM INT HUP

# 1. the three files into the lane's own folder t1762 (CPU lock), checked by sha256; the pictures' and the lane
#    cases file's sums are printed for the record
if [ ! -e $C/STAGED ]; then
  ST=$(date +%m%d-%H%M%S)
  (cd $K && sha256sum $KIT) > $C/kit.sha256 2>> $LOG || finish 1 "a file of the kit is missing in $K"
  pre || finish 1 "occupancy or warm-cover said not now for 30 min; nothing staged on $BOX"
  ok=0
  for i in 1 2 3; do
    ttp lock --cpu --timeout 900 $BOX -- rsync -a -e "$RSH" $K/job1762t.sh $K/drive1762t.py $K/cases1762t.json $BOX:$X/ >> $D/joblogs/tstage-$ST.log 2>&1 && { ok=1; break; }
    sleep 45
  done
  [ $ok -eq 1 ] || finish 1 "the kit could not be copied to $BOX:$X (see $D/joblogs/tstage-$ST.log)"
  ttp lock --cpu --timeout 900 $BOX -- $SSH $BOX "[ -e $T/READY ] && [ ! -e $T/HOLD ] || exit 75; cd $X && chmod +x job1762t.sh && sha256sum $KIT && [ -s tree-3dba04a274bc/COMMIT ] && [ -s tasks/$ARMENV ] && echo PICS \$(sha256sum $T/in/frames/ex4-first.png $T/in/frames/ex4-last.png | cut -c1-64) && echo STAGED-OK" >> $D/joblogs/tstage2-$ST.log 2>&1
  grep -aq STAGED-OK $D/joblogs/tstage2-$ST.log || finish 1 "the kit, the tree or the arm's env file is not whole in $BOX:$X, or the lane is closed (see $D/joblogs/tstage2-$ST.log)"
  grep -aE '^[0-9a-f]{64}  ' $D/joblogs/tstage2-$ST.log | cmp -s - $C/kit.sha256 || finish 1 "the staged files are not the kit's by sha256 ($D/joblogs/tstage2-$ST.log against $C/kit.sha256)"
  want="PICS $(sha256sum /home/smarton/fasth3/data/t1444/frames/ex4-first.png /home/smarton/fasth3/data/t1444/frames/ex4-last.png | cut -c1-64 | tr '\n' ' ' | sed 's/ $//')"
  # not a stop: with other pictures the first+last pair rests on this job's own all-dense clip (-d5), not task 1736's stock
  if [ "$(grep -a '^PICS ' $D/joblogs/tstage2-$ST.log | tail -n 1)" = "$want" ]; then pics="the same as task 1736's source by sha256"; else pics="NOT task 1736's source by sha256"; echo "$(now) $pics" > $C/PICS-DIFFER; fi
  now > $C/STAGED; say "kit staged in $BOX:$X; the lane's first and last pictures are $pics"
fi

# 2. the device job; a hold that ends 7, 75 or 255 is sent again
i=0; n6=0
while [ ! -e $C/JOB_DONE ] && [ $i -lt 4 ]; do i=$((i+1))
  pre || finish 1 "occupancy or warm-cover said not now for 30 min"
  tag=t1762dg$i-$(date +%H%M%S); CUR=$tag; n=0
  while :; do
    say "$tag start"; t0=$(date +%s)
    ttp lock --timeout 900 $BOX -- $SSH $BOX "[ -e $T/READY ] && [ ! -e $T/HOLD ] || exit 75; $X/job1762t.sh flash $tag 560 $L $PL $ARMENV flash" >> $D/joblogs/$tag.log 2>&1; rc=$?; t1=$(date +%s)
    if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then
      n=$((n+1)); [ $n -ge 12 ] && break
      say "$tag: rc $rc (lock busy, lane closed or ssh), try $n"; [ $rc -eq 255 ] && sleep 60; sleep 30; continue
    fi
    break
  done
  CUR=; RC=$rc
  s=$(grep -aoE 'end [^ ]+ after [0-9]+ s' $D/joblogs/$tag.log 2>/dev/null | tail -n 1 | grep -oE '[0-9]+ s$' | grep -oE '[0-9]+')
  [ -n "$s" ] || { if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then s=0; else s=$((t1 - t0)); fi; }
  [ "$s" -gt 0 ] && $P/harness/bin/fasth3-box-hours add $BOX 1762 $s "Flash T3 (2-3 sparse) with T2 and stock twins, 3 text prompts x 2 seeds and first+last seeds 42-44 ($tag, rc $rc)" >> $C/note.log 2>&1
  say "$tag rc=$rc ($s s on the device)"; echo "$tag $rc $s" >> $C/RCS
  fetch
  case $rc in
    0) now > $C/JOB_DONE ;;
    7|75|255) say "$tag: rc $rc, sent again" ;;
    6) n6=$((n6+1)); [ $n6 -ge 2 ] && finish 1 "job $tag failed twice (rc 6): $(grep -aiE 'error|refus|Traceback|FAILED' $D/joblogs/$tag.log | head -n 1 | cut -c1-200)" ;;
    *) finish 1 "job $tag ended $rc: $(grep -aiE 'error|refus|Traceback|FAILED|missing|SOAK' $D/joblogs/$tag.log | head -n 1 | cut -c1-200) (log $D/joblogs/$tag.log)" ;;
  esac
done
[ -e $C/JOB_DONE ] || finish 1 "the job did not finish in 4 sends (see $C/RCS)"

# 3. the clips, then the DONE line
finish 0
