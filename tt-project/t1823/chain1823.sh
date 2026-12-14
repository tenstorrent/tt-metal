#!/bin/bash
# chain1823.sh (task 1823, the device check of the 4-forward dense guard): chaink1801.sh cut down and changed for one
# device job on the lane yyz2-c21u08: it runs the tree of commit $CM below, the 4-forward dense guard before its landing.
#  1. stage (copies through `ttp copy`, checks under the CPU lock): the tree of that commit as
#     <lane>/t1823/tree-ec4e4c36866e, hard links against task 1801's tree-e0173af8d3b3 there (that tree is only read;
#     the lane's build a29b7b89691c serves it: no build input differs), this task's kit and its env file.
#  2. one job (text, st1, seed 42, one model load), worker env H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=1
#     H3_SOL_DENSE_LAYERS=0 H3_SOL_SPARSE_STEPS=2-4, no dense key and no job sparse key: a warm-up and a clip of 6
#     forwards with no steps key, then a warm-up and a clip with MINIMAX_H3_FLASH_STEPS_JOB=4 (drive1823.py sets it).
#  3. fetch the label's records and clips into $D/out/t1823-served/ and compare the hashes with the records of task 1801
#     (compare1823.py; $D/compare.json).
# The job: body 570 s at most, under the box's lock, after ttp occupancy, fasth3-warm-cover, READY and no HOLD.
# A job that ends 6 or with another failure is not sent again (a device fault gets no retry loop).
# Run it detached (`ttp detach`, with `--idle-ok`): it spends most of its life waiting for the box's lock.
# Last stdout line and $C/DONE-LINE: CHAIN1823 DONE rc=<the job's code>.
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; G=$P/worktrees/t1823
D=/home/smarton/fasth3/data/flash-4dense-guard; K=$G/tt-project/t1823; C=$D/chain; LOG=$C/chain.log
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; X=$T/t1823
CM=ec4e4c36866e; BK=a29b7b89691c; TREE=tree-$CM; BASE=$T/t1801/tree-e0173af8d3b3; BASECM=e0173af8d3b3
EK=served-sol5d1-sp24-$CM-$BK.env; LK=t1823-served
PK=wst1s-n243-f6-t-s42,st1s-n243-f6-t-s42,wst1s-n243-f4-t-s42,st1s-n243-f4-t-s42
KIT="job1823.sh drive1823.py cases1801.json tasks/$EK"
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RS=(ttp copy -- rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$RSH")
cd $R || exit 2
mkdir -p $C $D/joblogs $D/out/$LK $D/stage || exit 2
RC=none; CUR=
now(){ TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
say(){ echo "$(now) $*" | tee -a $LOG; }
whole(){ # every clip of the plan (warm-ups left out) is here
  local k; for k in ${PK//,/ }; do case $k in w*) continue ;; esac; [ -s $D/out/$LK/$LK-$k.mp4 ] || return 1; done; return 0
}
fetch(){ # fetch [mp4]: records and run.log of the label; with mp4 also its clips
  local n=0; local inc=(--include='*.json' --include='*.jsonl' --include='run.log' --include='ROWS-FAILED' --include='ARM-sol5d1' --include='done' --include='stopped')
  [ "${1:-}" = mp4 ] && inc+=(--include='*.mp4')
  while [ $n -lt 3 ]; do
    "${RS[@]}" "${inc[@]}" --exclude='*' $BOX:$X/out/$LK/ $D/out/$LK/ >> $LOG 2>&1 && return 0
    n=$((n+1)); sleep 20
  done
  say "fetch of $LK${1:+ with clips} failed"; return 1
}
finish(){ # finish <exit code> [why the chain stops]
  local ec=$1 why=${2:-}
  [ -n "$why" ] && { echo "$(now) $why" > $C/STOPPED; say "chain stops: $why"; }
  [ $ec -eq 0 ] && now > $C/DONE
  echo "CHAIN1823 DONE rc=$RC" > $C/DONE-LINE; echo "CHAIN1823 DONE rc=$RC" | tee -a $LOG; exit $ec
}
on_signal(){ # a signal to the chain: the hold's job is told to stop by its own stop mode (by pid, its own body only)
  trap '' TERM INT HUP
  [ -n "$CUR" ] && timeout 40 $SSH $BOX "$X/job1823.sh stop $CUR" >> $LOG 2>&1
  echo "$(now) a signal ended the chain${CUR:+ in hold $CUR (its job was told to stop)}" > $C/STOPPED
  echo "CHAIN1823 DONE rc=$RC" > $C/DONE-LINE; echo "CHAIN1823 DONE rc=$RC"; exit 143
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

say "chain1823 starts (pid $$)"
if [ -e $C/DONE ]; then say "done before"; cat $C/DONE-LINE; exit 0; fi
rm -f $C/STOPPED $C/DONE-LINE
trap on_signal TERM INT HUP

# 1. the tree and the kit
if [ ! -e $C/STAGED ]; then
  ST=$(date +%m%d-%H%M%S); SL=$D/joblogs/stage-$ST.log
  full=$(git -C $G rev-parse --verify "$CM^{commit}") || finish 1 "no commit $CM in $G"
  n=$(git -C $G diff --name-only $BASECM $full -- ttnn tt_metal runtime CMakeLists.txt cmake | wc -l)
  [ "$n" = 0 ] || finish 1 "$CM changes a build input against tree $BASECM: the lane's build does not serve it"
  W=$D/stage/$TREE
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $full models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new || finish 1 "git archive of $CM failed"
    echo $full > $W.new/COMMIT; mv $W.new $W
  fi
  (cd $K && sha256sum $KIT) > $C/kit.sha256 2>> $LOG || finish 1 "a file of the kit is missing in $K"
  pre || finish 1 "occupancy or warm-cover said not now for 30 min; nothing staged on $BOX"
  TS=$(cpu $SSH $BOX "[ -e $T/READY ] && [ ! -e $T/HOLD ] && [ -s $BASE/COMMIT ] && mkdir -p $X/out $X/jobs $X/stop $X/tasks && stat -c %Y $BASE/pytest.ini" 2>> $SL | tail -n 1)
  case $TS in ''|*[!0-9]*) finish 1 "the lane is closed, or tree-$BASECM is not there (see $SL)" ;; esac
  find $W -exec touch -h -d @$TS {} +
  "${RS[@]}" -c --link-dest=$BASE --stats $W/ $BOX:$X/$TREE/ >> $SL 2>&1 || finish 1 "the tree could not be copied to $BOX:$X/$TREE (see $SL)"
  (cd $K && "${RS[@]}" -R $KIT $BOX:$X/) >> $SL 2>&1 || finish 1 "the kit could not be copied to $BOX:$X (see $SL)"
  PF=models/tt_dit/pipelines/minimax_h3
  cpu $SSH $BOX "cd $X && chmod +x job1823.sh && sha256sum $KIT && echo TREE \$(cat $TREE/COMMIT) links \$(stat -c %h $TREE/pytest.ini) && echo PY \$(sha256sum $TREE/$PF/policy.py $TREE/$PF/pipeline_minimax_h3.py $TREE/$PF/pipeline_minimax_h3_flash.py | cut -c1-64) && echo NDIFF \$(nice -n 19 diff -rq $BASE $TREE | grep -c .) && nice -n 19 diff -rq $BASE $TREE | cut -c1-200 && echo STAGED-OK" >> $SL 2>&1
  grep -aq STAGED-OK $SL || finish 1 "the kit or the tree is not whole in $BOX:$X (see $SL)"
  grep -aE '^[0-9a-f]{64}  ' $SL | cmp -s - $C/kit.sha256 || finish 1 "the staged files are not the kit's by sha256 ($SL against $C/kit.sha256)"
  want="PY $(git -C $G show $full:$PF/policy.py | sha256sum | cut -c1-64) $(git -C $G show $full:$PF/pipeline_minimax_h3.py | sha256sum | cut -c1-64) $(git -C $G show $full:$PF/pipeline_minimax_h3_flash.py | sha256sum | cut -c1-64)"
  [ "$(grep -a '^PY ' $SL | tail -n 1)" = "$want" ] || finish 1 "the staged policy.py or a pipeline file is not commit $CM's by sha256 (see $SL)"
  now > $C/STAGED; say "staged in $BOX:$X: $(grep -a '^TREE ' $SL | tail -n 1); $(grep -a '^NDIFF ' $SL | tail -n 1) files differ from tree-$BASECM"
fi

# 2. the one device job; a hold that ends 7 (stopped on time), 75 or 255 (it did not run) is sent again, nothing else
i=0
while [ ! -e $C/JOB_DONE ] && [ $i -lt 2 ]; do i=$((i+1))
  pre || finish 1 "occupancy or warm-cover said not now for 30 min"
  tag=t1823g$i-$(date +%H%M%S); CUR=$tag; n=0
  while :; do
    say "$tag start"; t0=$(date +%s)
    ttp lock --timeout 900 $BOX -- $SSH $BOX "[ -e $T/READY ] && [ ! -e $T/HOLD ] || exit 75; $X/job1823.sh flash $tag 570 $LK $PK $EK flash" >> $D/joblogs/$tag.log 2>&1; rc=$?; t1=$(date +%s)
    if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then
      n=$((n+1)); [ $n -ge 12 ] && break
      say "$tag: rc $rc (lock busy, lane closed or ssh), try $n"; [ $rc -eq 255 ] && sleep 60; sleep 30; continue
    fi
    break
  done
  CUR=; RC=$rc
  s=$(grep -aoE 'end [^ ]+ after [0-9]+ s' $D/joblogs/$tag.log 2>/dev/null | tail -n 1 | grep -oE '[0-9]+ s$' | grep -oE '[0-9]+')
  [ -n "$s" ] || { if [ $rc -eq 75 ] || [ $rc -eq 255 ]; then s=0; else s=$((t1 - t0)); fi; }
  [ "$s" -gt 0 ] && $P/harness/bin/fasth3-box-hours add $BOX 1823 $s "Flash 4-forward dense guard check on head $CM: text seed 42, 6 forwards and key 4 under the worker's sparse 2-4 ($tag, rc $rc)" >> $C/note.log 2>&1
  say "$tag rc=$rc ($s s on the device)"; echo "$tag $rc $s" >> $C/RCS
  fetch
  [ $rc -eq 0 ] && { fetch mp4; say "here: $(ls $D/out/$LK/*.mp4 2>/dev/null | wc -l) clips of $LK"; }
  case $rc in
    0) now > $C/JOB_DONE ;;
    7) say "$tag: rc 7 (stopped on time), sent again" ;;
    75|255) finish 1 "job $tag did not run in 12 tries (rc $rc: lock busy, lane closed or ssh)" ;;
    *) finish 1 "job $tag ended $rc: $(grep -aiE 'error|refus|Traceback|FAILED|missing|SOAK' $D/joblogs/$tag.log | head -n 1 | cut -c1-200) (log $D/joblogs/$tag.log)" ;;
  esac
done
[ -e $C/JOB_DONE ] || finish 1 "the job did not finish in 2 sends (see $C/RCS)"
RC=0
whole || { fetch mp4; whole || { say "a clip of $LK is not here yet"; echo "CHAIN1823 DONE rc=$RC" | tee -a $LOG > $C/DONE-LINE; exit 5; }; }

# 3. the hashes against the records of task 1801
python3 $K/compare1823.py $D/out/$LK/results.jsonl $D/compare.json >> $LOG 2>&1; say "compare: rc $? ($(tail -n 1 $LOG | cut -c1-200))"
finish 0
