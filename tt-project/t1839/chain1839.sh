#!/bin/bash
# chain1839.sh (task 1839): the fair text brightness read of Flash at the card's 4-step grid, dense, with the first
# forward at two-thirds size (arm, token -r: our own lever, off everywhere), on lane yyz2-d30u08 (coordinator update 21:10 PST 12-13, message id 5636: that lane was free, yyz2-c21u08 was held by task 1840). From chain1815.sh.
#  1. stage (CPU lock): the tree of commit 0443ec2fe0de (ltx-rt tip 721c4cfd08d2 + the endpoint fix e22a55b68f4d that
#     task 1815's arm ran with; local, never pushed) as <lane>/t1839/tree-0443ec2fe0de (hard links against the lane's
#     tree-3dba04a274bc; the lane's build a29b7b89691c serves it: no build input differs), the kit, its env file.
#  2. one job, one model load, text only (st1): 4-step dense twin block, arm block (-r), 6-step dense block (-f6- -d5),
#     each a warm clip and seeds 42-49; then seeds 50 and 51 of each kind if the body's 570 s allow. The arm's request
#     keys are set per clip by drive1839.py (MINIMAX_H3_LOWRES_STEPS=1, MINIMAX_H3_LOWRES_SCALE=2/3; upscale bicubic,
#     the tree's default, as in task 1815).
#  3. fetch the label's records and clips into $D/out/<label>/.
# The job: body 570 s at most, under the box's lock, after ttp occupancy, fasth3-warm-cover, READY and no HOLD.
# A hold that ends 7, 75 or 255 is sent again (finished clips stay), four sends at most. No reset, no kill by name.
# Started by: ttp detach chain1839 --idle-ok "waits on the yyz2-d30u08 lock" -- bash <this file>
# Last stdout line and $C/DONE-LINE: CHAIN1839 DONE rc=<last job's code>. Exit 0 done and fetched, 1 stopped ($C/STOPPED),
# 5 job done but a clip is not here yet (start it again: only the fetch runs).
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; G=$R; K=$P/t1839
D=/home/smarton/fasth3/data/flash-4step-twothirds; C=$D/chain1839; LOG=$C/chain.log
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; X=$T/t1839
CM=0443ec2fe0de; BK=a29b7b89691c; TREE=tree-$CM; BASE=$T/tree-3dba04a274bc
EK=served-sol5d1-$CM-$BK.env; LT=t1839-served
plan(){ # plan <seeds...>: for each kind (twin f4 d3, arm f4 d3 -r, 6-step f6 d5) the clips of these seeds; a seed
  # written w42 is the kind's warm clip
  local p= k s
  for k in f4-t:-d3 f4-t:-d3-r f6-t:-d5; do
    for s in "$@"; do case $s in w*) p=$p,wst1s-n243-${k%%:*}-s${s#w}${k##*:} ;; *) p=$p,st1s-n243-${k%%:*}-s$s${k##*:} ;; esac; done
  done
  echo ${p#,}
}
PT=$(plan w42 42 43 44 45 46 47 48 49),$(plan 50 51)
KIT="job1839.sh drive1839.py cases1839.json tasks/$EK"
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$RSH")
cd $R || exit 2
mkdir -p $C $D/joblogs $D/out/$LT $D/stage || exit 2
RC=none; CUR=; CURJOB=
now(){ TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
say(){ echo "$(now) $*" | tee -a $LOG; }
whole(){ # whole <label> <plan>: every clip of the plan (warm-ups left out) is here
  local k; for k in ${2//,/ }; do case $k in w*) continue ;; esac; [ -s $D/out/$1/$1-$k.mp4 ] || return 1; done; return 0
}
fetch(){ # fetch <label> [mp4]: records and run.log of the label; with mp4 also its clips
  local n=0; local inc=(--include='*.json' --include='*.jsonl' --include='run.log' --include='ROWS-FAILED' --include='ARM-sol5d1' --include='done' --include='stopped')
  [ "${2:-}" = mp4 ] && inc+=(--include='*.mp4')
  while [ $n -lt 3 ]; do
    ttp lock --cpu --timeout 900 $BOX -- "${RS[@]}" "${inc[@]}" --exclude='*' \
      $BOX:$X/out/$1/ $D/out/$1/ >> $LOG 2>&1 && return 0
    n=$((n+1)); sleep 20
  done
  say "fetch of $1${2:+ with clips} failed"; return 1
}
finish(){ # finish <exit code> [why the chain stops]
  local ec=$1 why=${2:-}
  [ -n "$why" ] && { echo "$(now) $why" > $C/STOPPED; say "chain stops: $why"; }
  [ $ec -eq 0 ] && now > $C/DONE
  echo "CHAIN1839 DONE rc=$RC" > $C/DONE-LINE; echo "CHAIN1839 DONE rc=$RC" | tee -a $LOG; exit $ec
}
on_signal(){ # a signal to the chain: the hold's job is told to stop by its own stop mode (by pid, its own body only)
  trap '' TERM INT HUP
  [ -n "$CUR" ] && timeout 40 $SSH $BOX "$X/$CURJOB stop $CUR" >> $LOG 2>&1
  echo "$(now) a signal ended the chain${CUR:+ in hold $CUR (its job was told to stop)}" > $C/STOPPED
  echo "CHAIN1839 DONE rc=$RC" > $C/DONE-LINE; echo "CHAIN1839 DONE rc=$RC"; exit 143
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
cpu(){ ttp lock --cpu --timeout 900 $BOX -- "$@"; }

say "chain1839 starts (pid $$)"
if [ -e $C/DONE ]; then say "done before"; cat $C/DONE-LINE; exit 0; fi
rm -f $C/STOPPED $C/DONE-LINE
trap on_signal TERM INT HUP

# 1. the tree and the kit
if [ ! -e $C/STAGED ]; then
  ST=$(date +%m%d-%H%M%S); SL=$D/joblogs/stage-$ST.log
  full=$(git -C $G rev-parse --verify "$CM^{commit}") || finish 1 "no commit $CM in $G"
  n=$(git -C $G diff --name-only 3dba04a274bc $full -- ttnn tt_metal runtime | wc -l)
  [ "$n" = 0 ] || finish 1 "$CM changes ttnn, tt_metal or runtime against tree 3dba04a274bc: the lane's build does not serve it"
  W=$D/stage/$TREE
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $full models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new || finish 1 "git archive of $CM failed"
    echo $full > $W.new/COMMIT; mv $W.new $W
  fi
  (cd $K && sha256sum $KIT) > $C/kit.sha256 2>> $LOG || finish 1 "a file of the kit is missing in $K"
  pre || finish 1 "occupancy or warm-cover said not now for 30 min; nothing staged on $BOX"
  TS=$(cpu $SSH $BOX "[ -e $T/READY ] && [ ! -e $T/HOLD ] && [ -s $BASE/COMMIT ] && mkdir -p $X/out $X/jobs $X/stop $X/tasks && stat -c %Y $BASE/pytest.ini" 2>> $SL | tail -n 1)
  case $TS in ''|*[!0-9]*) finish 1 "the lane is closed, or the lane's tree 3dba04a274bc is not there (see $SL)" ;; esac
  find $W -exec touch -h -d @$TS {} +
  cpu "${RS[@]}" -c --link-dest=$BASE --stats $W/ $BOX:$X/$TREE/ >> $SL 2>&1 || finish 1 "the tree could not be copied to $BOX:$X/$TREE (see $SL)"
  (cd $K && cpu "${RS[@]}" -R $KIT $BOX:$X/) >> $SL 2>&1 || finish 1 "the kit could not be copied to $BOX:$X (see $SL)"
  PF=models/tt_dit/pipelines/minimax_h3
  cpu $SSH $BOX "cd $X && chmod +x job1839.sh && sha256sum $KIT && echo TREE \$(cat $TREE/COMMIT) links \$(stat -c %h $TREE/pytest.ini) && echo PY \$(sha256sum $TREE/$PF/pipeline_minimax_h3_flash.py $TREE/$PF/pipeline_minimax_h3.py | cut -c1-64) && echo NDIFF \$(diff -rq $BASE $TREE | grep -c .) && diff -rq $BASE $TREE | cut -c1-200 && echo STAGED-OK" >> $SL 2>&1
  grep -aq STAGED-OK $SL || finish 1 "the kit or the tree is not whole in $BOX:$X (see $SL)"
  grep -aE '^[0-9a-f]{64}  ' $SL | cmp -s - $C/kit.sha256 || finish 1 "the staged files are not the kit's by sha256 ($SL against $C/kit.sha256)"
  want="PY $(git -C $G show $full:$PF/pipeline_minimax_h3_flash.py | sha256sum | cut -c1-64) $(git -C $G show $full:$PF/pipeline_minimax_h3.py | sha256sum | cut -c1-64)"
  [ "$(grep -a '^PY ' $SL | tail -n 1)" = "$want" ] || finish 1 "the staged Flash pipeline or pipeline file is not commit $CM's by sha256 (see $SL)"
  now > $C/STAGED; say "staged in $BOX:$X: $(grep -a '^TREE ' $SL | tail -n 1); $(grep -a '^NDIFF ' $SL | tail -n 1) files differ from the lane's tree 3dba04a274bc"
fi

# 2 and 3. the two device jobs; a hold that ends 7, 75 or 255 is sent again
job(){ # job <letter> <job script> <label> <plan> <env file> <what>
  local q=$1 js=$2 L=$3 PL=$4 E=$5 what=$6 i=0 n6=0 n rc s t0 t1 tag
  while [ ! -e $C/JOB_DONE-$q ] && [ $i -lt 4 ]; do i=$((i+1))
    pre || finish 1 "occupancy or warm-cover said not now for 30 min"
    tag=t1839$q$i-$(date +%H%M%S); CUR=$tag; CURJOB=$js; n=0
    while :; do
      say "$tag start"; t0=$(date +%s)
      ttp lock --timeout 900 $BOX -- $SSH $BOX "[ -e $T/READY ] && [ ! -e $T/HOLD ] || exit 75; $X/$js flash $tag 570 $L $PL $E flash" >> $D/joblogs/$tag.log 2>&1; rc=$?; t1=$(date +%s)
      if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then
        n=$((n+1)); [ $n -ge 12 ] && break
        say "$tag: rc $rc (lock busy, lane closed or ssh), try $n"; [ $rc -eq 255 ] && sleep 60; sleep 30; continue
      fi
      break
    done
    CUR=; RC=$rc
    s=$(grep -aoE 'end [^ ]+ after [0-9]+ s' $D/joblogs/$tag.log 2>/dev/null | tail -n 1 | grep -oE '[0-9]+ s$' | grep -oE '[0-9]+')
    [ -n "$s" ] || { if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then s=0; else s=$((t1 - t0)); fi; }
    [ "$s" -gt 0 ] && $P/harness/bin/fasth3-box-hours add $BOX 1839 $s "$what ($tag, rc $rc)" >> $C/note.log 2>&1
    say "$tag rc=$rc ($s s on the device)"; echo "$tag $rc $s" >> $C/RCS
    fetch $L
    [ $rc -eq 0 ] && { fetch $L mp4; say "here: $(ls $D/out/$L/*.mp4 2>/dev/null | wc -l) clips of $L"; }
    case $rc in
      0) now > $C/JOB_DONE-$q ;;
      7|75|255) say "$tag: rc $rc, sent again" ;;
      6) n6=$((n6+1)); [ $n6 -ge 2 ] && finish 1 "job $tag failed twice (rc 6): $(grep -aiE 'error|refus|Traceback|FAILED' $D/joblogs/$tag.log | head -n 1 | cut -c1-200)" ;;
      *) finish 1 "job $tag ended $rc: $(grep -aiE 'error|refus|Traceback|FAILED|missing|SOAK' $D/joblogs/$tag.log | head -n 1 | cut -c1-200) (log $D/joblogs/$tag.log)" ;;
    esac
  done
  [ -e $C/JOB_DONE-$q ] || finish 1 "job $q did not finish in 4 sends (see $C/RCS)"
}
job a job1839.sh $LT $PT $EK "Flash text, seeds 42-51: 4-step dense twin, forward 1 at two-thirds size, 6-step dense"
RC=0
for q in "$LT $PT"; do set -- $q
  whole $1 $2 || { fetch $1 mp4; whole $1 $2 || { say "a clip of $1 is not here yet"; echo "CHAIN1839 DONE rc=$RC" | tee -a $LOG > $C/DONE-LINE; exit 5; }; }
done
finish 0
