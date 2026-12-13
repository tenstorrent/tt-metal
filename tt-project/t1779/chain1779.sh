#!/bin/bash
# chain1779.sh (task 1779): the device proof of the Flash keys on lane yyz2-c21u08, modelled on t1762/tailg1762.sh.
#  1. stage (CPU lock): the tree of commit 2c73936f4952 as <lane>/t1779/tree-2c73936f4952 (hard links against task
#     1762's tree; the lane's build a29b7b89691c serves it: no build input differs), the kit and its two env files.
#  2. job s (keys unset, job1779s.sh): text st1 seed 42 and first+last ex4 seed 42, each after its warm-up clip.
#  3. job k (the keys' worker env, job1779.sh): text and first+last seed 42 as T2 (H3_SOL_SPARSE_STEPS_JOB=2-4),
#     T3 (2-3) and every forward dense (H3_SOL_DENSE_JOB=1), from the same noise.
#  4. fetch the two labels' records (no clips: the proof is by hash) into $D/out/.
# Each job: body 450 s at most, under the box's lock, after ttp occupancy, fasth3-warm-cover, READY and no HOLD.
# A hold that ends 7, 75 or 255 is sent again (finished clips stay), four sends at most. No reset, no kill by name.
# Started by: ttp detach chain1779 --idle-ok "waits on the yyz2-c21u08 lock" -- bash <this file>
# Last stdout line and $C/DONE-LINE: CHAIN1779 DONE rc=<last job's code>. Exit 0 done and fetched, 1 stopped ($C/STOPPED).
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; G=$P/worktrees/t1779; K=$G/tt-project/t1779
D=/home/smarton/fasth3/data/flash-keys; C=$D/chain; LOG=$C/chain.log
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; X=$T/t1779
CM=2c73936f4952; BK=a29b7b89691c; TREE=tree-$CM; BASE=$T/t1762/tree-3dba04a274bc
ES=served-$CM-$BK.env; EK=served-sol5d1-$CM-$BK.env; LS=t1779s-served; LK=t1779k-served
PS=wst1s-n243-f6-t-s42,st1s-n243-f6-t-s42,wex4s-n243-f6-e-s42,ex4s-n243-f6-e-s42
PK=wst1s-n243-f6-t-s42,st1s-n243-f6-t-s42-d2,st1s-n243-f6-t-s42-d3,st1s-n243-f6-t-s42-d5,wex4s-n243-f6-e-s42,ex4s-n243-f6-e-s42-d2,ex4s-n243-f6-e-s42-d3,ex4s-n243-f6-e-s42-d5
KIT="job1779.sh job1779s.sh drive1779.py drive1762.py cases1762t.json tasks/$ES tasks/$EK"
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$RSH")
cd $R || exit 2
mkdir -p $C $D/joblogs $D/out/$LS $D/out/$LK $D/stage || exit 2
RC=none; CUR=; CURJOB=
now(){ TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
say(){ echo "$(now) $*" | tee -a $LOG; }
fetch(){ # fetch <label>: records and run.log of the label
  local n=0
  while [ $n -lt 3 ]; do
    ttp lock --cpu --timeout 900 $BOX -- "${RS[@]}" --include='*.json' --include='*.jsonl' --include='run.log' --include='ROWS-FAILED' --exclude='*' \
      $BOX:$X/out/$1/ $D/out/$1/ >> $LOG 2>&1 && return 0
    n=$((n+1)); sleep 20
  done
  say "fetch of $1 failed"; return 1
}
finish(){ # finish <exit code> [why the chain stops]
  local ec=$1 why=${2:-}
  [ -n "$why" ] && { echo "$(now) $why" > $C/STOPPED; say "chain stops: $why"; }
  [ $ec -eq 0 ] && now > $C/DONE
  echo "CHAIN1779 DONE rc=$RC" > $C/DONE-LINE; echo "CHAIN1779 DONE rc=$RC" | tee -a $LOG; exit $ec
}
on_signal(){ # a signal to the chain: the hold's job is told to stop by its own stop mode (by pid, its own body only)
  trap '' TERM INT HUP
  [ -n "$CUR" ] && timeout 40 $SSH $BOX "$X/$CURJOB stop $CUR" >> $LOG 2>&1
  echo "$(now) a signal ended the chain${CUR:+ in hold $CUR (its job was told to stop)}" > $C/STOPPED
  echo "CHAIN1779 DONE rc=$RC" > $C/DONE-LINE; echo "CHAIN1779 DONE rc=$RC"; exit 143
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

say "chain1779 starts (pid $$)"
if [ -e $C/DONE ]; then say "done before"; cat $C/DONE-LINE; exit 0; fi
rm -f $C/STOPPED $C/DONE-LINE
trap on_signal TERM INT HUP

# 1. the tree and the kit
if [ ! -e $C/STAGED ]; then
  ST=$(date +%m%d-%H%M%S); SL=$D/joblogs/stage-$ST.log
  full=$(git -C $G rev-parse --verify "$CM^{commit}") || finish 1 "no commit $CM in $G"
  n=$(git -C $G diff --name-only 3dba04a274bc $full -- ttnn tt_metal runtime | wc -l)
  [ "$n" = 0 ] || finish 1 "$CM changes ttnn, tt_metal or runtime against task 1762's tree: the lane's build does not serve it"
  W=$D/stage/$TREE
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $full models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new || finish 1 "git archive of $CM failed"
    echo $full > $W.new/COMMIT; mv $W.new $W
  fi
  (cd $K && sha256sum $KIT) > $C/kit.sha256 2>> $LOG || finish 1 "a file of the kit is missing in $K"
  pre || finish 1 "occupancy or warm-cover said not now for 30 min; nothing staged on $BOX"
  TS=$(cpu $SSH $BOX "[ -e $T/READY ] && [ ! -e $T/HOLD ] && [ -s $BASE/COMMIT ] && mkdir -p $X/out $X/jobs $X/stop $X/tasks && stat -c %Y $BASE/pytest.ini" 2>> $SL | tail -n 1)
  case $TS in ''|*[!0-9]*) finish 1 "the lane is closed, or task 1762's tree is not there (see $SL)" ;; esac
  find $W -exec touch -h -d @$TS {} +
  cpu "${RS[@]}" -c --link-dest=$BASE --stats $W/ $BOX:$X/$TREE/ >> $SL 2>&1 || finish 1 "the tree could not be copied to $BOX:$X/$TREE (see $SL)"
  (cd $K && cpu "${RS[@]}" -R $KIT $BOX:$X/) >> $SL 2>&1 || finish 1 "the kit could not be copied to $BOX:$X (see $SL)"
  PF=models/tt_dit/pipelines/minimax_h3
  cpu $SSH $BOX "cd $X && chmod +x job1779.sh job1779s.sh && sha256sum $KIT && echo TREE \$(cat $TREE/COMMIT) links \$(stat -c %h $TREE/pytest.ini) && echo PY \$(sha256sum $TREE/$PF/policy.py $TREE/$PF/pipeline_minimax_h3.py | cut -c1-64) && echo NDIFF \$(diff -rq $BASE $TREE | grep -c .) && diff -rq $BASE $TREE | cut -c1-200 && echo STAGED-OK" >> $SL 2>&1
  grep -aq STAGED-OK $SL || finish 1 "the kit or the tree is not whole in $BOX:$X (see $SL)"
  grep -aE '^[0-9a-f]{64}  ' $SL | cmp -s - $C/kit.sha256 || finish 1 "the staged files are not the kit's by sha256 ($SL against $C/kit.sha256)"
  want="PY $(git -C $G show $full:$PF/policy.py | sha256sum | cut -c1-64) $(git -C $G show $full:$PF/pipeline_minimax_h3.py | sha256sum | cut -c1-64)"
  [ "$(grep -a '^PY ' $SL | tail -n 1)" = "$want" ] || finish 1 "the staged policy.py or pipeline file is not commit $CM's by sha256 (see $SL)"
  now > $C/STAGED; say "staged in $BOX:$X: $(grep -a '^TREE ' $SL | tail -n 1); $(grep -a '^NDIFF ' $SL | tail -n 1) files differ from task 1762's tree"
fi

# 2 and 3. the two device jobs; a hold that ends 7, 75 or 255 is sent again
job(){ # job <letter> <job script> <label> <plan> <env file> <what>
  local q=$1 js=$2 L=$3 PL=$4 E=$5 what=$6 i=0 n6=0 n rc s t0 t1 tag
  while [ ! -e $C/JOB_DONE-$q ] && [ $i -lt 4 ]; do i=$((i+1))
    pre || finish 1 "occupancy or warm-cover said not now for 30 min"
    tag=t1779$q$i-$(date +%H%M%S); CUR=$tag; CURJOB=$js; n=0
    while :; do
      say "$tag start"; t0=$(date +%s)
      ttp lock --timeout 900 $BOX -- $SSH $BOX "[ -e $T/READY ] && [ ! -e $T/HOLD ] || exit 75; $X/$js flash $tag 450 $L $PL $E flash" >> $D/joblogs/$tag.log 2>&1; rc=$?; t1=$(date +%s)
      if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then
        n=$((n+1)); [ $n -ge 12 ] && break
        say "$tag: rc $rc (lock busy, lane closed or ssh), try $n"; [ $rc -eq 255 ] && sleep 60; sleep 30; continue
      fi
      break
    done
    CUR=; RC=$rc
    s=$(grep -aoE 'end [^ ]+ after [0-9]+ s' $D/joblogs/$tag.log 2>/dev/null | tail -n 1 | grep -oE '[0-9]+ s$' | grep -oE '[0-9]+')
    [ -n "$s" ] || { if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then s=0; else s=$((t1 - t0)); fi; }
    [ "$s" -gt 0 ] && $P/harness/bin/fasth3-box-hours add $BOX 1779 $s "$what ($tag, rc $rc)" >> $C/note.log 2>&1
    say "$tag rc=$rc ($s s on the device)"; echo "$tag $rc $s" >> $C/RCS
    fetch $L
    case $rc in
      0) now > $C/JOB_DONE-$q ;;
      7|75|255) say "$tag: rc $rc, sent again" ;;
      6) n6=$((n6+1)); [ $n6 -ge 2 ] && finish 1 "job $tag failed twice (rc 6): $(grep -aiE 'error|refus|Traceback|FAILED' $D/joblogs/$tag.log | head -n 1 | cut -c1-200)" ;;
      *) finish 1 "job $tag ended $rc: $(grep -aiE 'error|refus|Traceback|FAILED|missing|SOAK' $D/joblogs/$tag.log | head -n 1 | cut -c1-200) (log $D/joblogs/$tag.log)" ;;
    esac
  done
  [ -e $C/JOB_DONE-$q ] || finish 1 "job $q did not finish in 4 sends (see $C/RCS)"
}
job k job1779.sh $LK $PK $EK "Flash keys proof: T2, T3 and all dense by the tree's keys, text and first+last seed 42"
job s job1779s.sh $LS $PS $ES "Flash keys proof: keys unset, text and first+last seed 42"
finish 0
