#!/bin/bash
# send1772.sh stage <box> | send <box> <tag> <budget at most 570>: task 1772's one device job (three clips in one
# process: 10 s, 5 s, the 10 s again, LightX2V as served) on a FastH3 lane, under the box's shared lock (the lanes have
# no broker). A copy of tt-project/t1740/swap/send1740.sh. stage: my folder <lane>/t1772 (a hard-link copy of the staged
# tree of ltx-rt 3dba04a274bc with the Python files of my head laid over it as new files, the driver, the job script,
# the env file). send: job1772.sh started detached on the box, its rc file read, then the clips, sound rows and logs
# brought back (no .yuv). Exit of send: the job's (0 done, 7 send again), 75 not now, 255 not started or no rc read.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/worktrees/t1772; D=/home/smarton/fasth3/data/t1772
S="ssh -o BatchMode=yes -o ConnectTimeout=12"; C=3dba04a274bc; N=4faae95565f6; K=a29b7b89691c
LABEL=${T1772_LABEL:-t1772lx-served}; ENVF=served-$N-$K.env
PLAN=${T1772_PLAN:-lex4s-n243-f4-a-s44,lex4s-n124-f4-a-s44,lex4s-n243-f4-a-s44-r2}
lane() {
  case $1 in
  yyz2-c21u08) T=/mnt/raid/smarton/fasth3-c21u08; BASE=t1757/tree-$C ;;
  yyz2-d30u08) T=/mnt/raid/smarton/fasth3-d30u08; BASE=t1756/tree-$C ;;
  *) echo "send1772: $1 is not a lane this script knows"; exit 2 ;;
  esac
}
MODE=${1:?stage or send}
if [ "$MODE" = stage ]; then
  BOX=${2:?box}; lane $BOX; mkdir -p $D/stage/tasks $D/stage/over
  printf 'T1593_TREE=tree-%s\nT1700_BUILD=%s\n' $N $K > $D/stage/tasks/$ENVF
  # the files of my head that differ from the staged tree, taken from git (never from the working files)
  git -C $H diff --name-only $C $N -- . ':!tt-project' > $D/stage/over.list || exit 1
  rm -rf $D/stage/over; mkdir -p $D/stage/over
  while IFS= read -r f; do mkdir -p $D/stage/over/$(dirname $f); git -C $H show $N:$f > $D/stage/over/$f || exit 1; done < $D/stage/over.list
  echo $N > $D/stage/over/COMMIT
  timeout 120 $S -n $BOX "set -e; mkdir -p $T/t1772/in $T/t1772/tasks $T/t1772/out $T/t1772/jobs $T/t1772/stop; [ -d $T/t1772/tree-$N ] || cp -al $T/$BASE $T/t1772/tree-$N" || exit 1
  RS=(nice -n 19 rsync -a -c --partial --timeout=120 -e "$S")
  # no --inplace: rsync writes a new file and renames it, so the base tree's hard-linked file stays as it is
  "${RS[@]}" $D/stage/over/ $BOX:$T/t1772/tree-$N/ || exit 1
  "${RS[@]}" $H/tt-project/t1772/drive1772.py $H/tt-project/t1772/job1772.sh $BOX:$T/t1772/ || exit 1
  "${RS[@]}" $D/stage/tasks/$ENVF $BOX:$T/t1772/tasks/ || exit 1
  (cd $D/stage/over && sha256sum $(cat $D/stage/over.list) COMMIT) > $D/stage/over.sha
  timeout 60 $S $BOX "cd $T/t1772 && chmod +x job1772.sh && cat tree-$N/COMMIT $T/$BASE/COMMIT && cat tasks/$ENVF && grep -c '# READY1205' drive1772.py && sha256sum $T/in/frames/ex4-first.png | cut -c1-64 && cd tree-$N && sha256sum -c --quiet - && echo overlay-ok" < $D/stage/over.sha
  exit $?
fi
[ "$MODE" = send ] || [ "$MODE" = --held ] || { echo "send1772: stage or send"; exit 2; }
if [ "$MODE" = send ]; then
  BOX=${2:?box}; TAG=${3:?tag}; BUDGET=${4:?budget}; lane $BOX
  [ "$BUDGET" -le 570 ] || { echo "budget at most 570 s"; exit 2; }
  mkdir -p $D/jobs
  ttp occupancy $BOX --step test > $D/jobs/$TAG.gate 2>&1 || { echo "send1772: occupancy says not now: $(tail -n 1 $D/jobs/$TAG.gate | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
  exec ttp lock --timeout ${T1772_LOCK_TIMEOUT:-600} $BOX -- bash $H/tt-project/t1772/send1772.sh --held "$BOX" "$TAG" "$BUDGET"
fi
BOX=$2; TAG=$3; BUDGET=$4; lane $BOX; mkdir -p $D/jobs
# staged in the same hold (seconds: a hard-link copy and ten small files), so the job never starts on a half-staged tree
bash $H/tt-project/t1772/send1772.sh stage $BOX > $D/jobs/$TAG.stage 2>&1
grep -q overlay-ok $D/jobs/$TAG.stage && grep -q fa775f75695ceac3a41b5248808690089600e5eb3661428791af86c8fcee7ba9 $D/jobs/$TAG.stage ||
  { echo "send1772: staging failed: $(tail -n 2 $D/jobs/$TAG.stage | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 255; }
$P/harness/bin/fasth3-warm-cover $BOX > $D/jobs/$TAG.cover 2>&1 || { echo "send1772: warm-cover says not now: $(tail -n 1 $D/jobs/$TAG.cover | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
t0=$(date +%s); rc=
CALL="bash $T/t1772/job1772.sh flash $TAG $BUDGET $LABEL $PLAN $ENVF lightx2v"
timeout 40 $S $BOX "rm -f $T/t1772/jobs/$TAG.rc; setsid nohup bash -c '$CALL > $T/t1772/jobs/$TAG.out 2>&1; echo \$? > $T/t1772/jobs/$TAG.rc' < /dev/null > /dev/null 2>&1 & echo started" > $D/jobs/$TAG.start
grep -q started $D/jobs/$TAG.start || { echo "send1772: $TAG not started: $(tail -n 1 $D/jobs/$TAG.start | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 255; }
while [ $(date +%s) -lt $((t0 + BUDGET + 60)) ]; do
  sleep 20
  rc=$(timeout 25 $S $BOX "cat $T/t1772/jobs/$TAG.rc 2> /dev/null" 2> /dev/null | head -n 1)
  case $rc in ''|*[!0-9]*) rc= ;; *) break ;; esac
done
timeout 40 $S $BOX "cat $T/t1772/jobs/$TAG.out; echo ---- flash.log; tail -n 60 $T/t1772/jobs/$TAG/flash.log" > $D/jobs/$TAG.log 2>&1
mkdir -p $D/out
rsync -a --partial --timeout=120 -e "$S" --exclude '*.yuv' --exclude '*-part-*' $BOX:$T/t1772/out/ $D/out/ >> $D/jobs/$TAG.log 2>&1
echo "send1772: $TAG rc ${rc:-none read} after $(($(date +%s) - t0)) s on $BOX" >> $D/jobs/$TAG.log
tail -n 6 $D/jobs/$TAG.log | cut -c1-240
$P/harness/bin/fasth3-box-hours add $BOX 1772 $(($(date +%s) - t0)) "vocoder shape: LightX2V as served, 10 s, 5 s and the 10 s again in one process (job $TAG)" > /dev/null 2>&1
exit ${rc:-255}
