#!/bin/bash
# send1740.sh stage <box> | send <box> <tag> <budget at most 570>: task 1740's one device job of the latent swap
# (message 5291) on a FastH3 lane (yyz2-c21u08 or yyz2-d30u08), under the box's shared lock (the lanes have no
# broker). stage: my folder <lane>/t1740 (a hard-link copy of the staged ltx-rt tip tree, the driver, the job script,
# the authors' final rows, the env file). send: job1740.sh started detached on the box, its rc file read, then the
# clips, rows and logs brought back (no .yuv). Exit of send: the job's (0 done, 7 send again), 75 not now, 255 not
# started or no rc read. Pattern: tt-project/t1760/send1760.sh.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1740/swap
S="ssh -o BatchMode=yes -o ConnectTimeout=12"; C=3dba04a274bc; K=a29b7b89691c
LABEL=${T1740_LABEL:-t1740lx-served}; PLAN=${T1740_PLAN:-lex4s-n107-f4-a-s44}; ENVF=served-$C-$K.env
lane() {
  case $1 in
  yyz2-c21u08) T=/mnt/raid/smarton/fasth3-c21u08; BASE=t1757/tree-$C ;;
  yyz2-d30u08) T=/mnt/raid/smarton/fasth3-d30u08; BASE=t1756/tree-$C ;;
  *) echo "send1740: $1 is not a lane this script knows"; exit 2 ;;
  esac
}
MODE=${1:?stage or send}
if [ "$MODE" = stage ]; then
  BOX=${2:?box}; lane $BOX; mkdir -p $D/stage/tasks
  printf 'T1593_TREE=tree-%s\nT1700_BUILD=%s\n' $C $K > $D/stage/tasks/$ENVF
  timeout 120 $S -n $BOX "set -e; mkdir -p $T/t1740/in $T/t1740/tasks $T/t1740/out $T/t1740/jobs $T/t1740/stop; [ -d $T/t1740/tree-$C ] || cp -al $T/$BASE $T/t1740/tree-$C" || exit 1
  RS=(nice -n 19 rsync -a -c --partial --timeout=120 -e "$S")
  "${RS[@]}" $P/t1740/swap/drive1740.py $P/t1740/swap/job1740.sh $P/t1740/swap/split1740.sh $BOX:$T/t1740/ || exit 1
  "${RS[@]}" $D/stage/tasks/$ENVF $BOX:$T/t1740/tasks/ || exit 1
  "${RS[@]}" $D/rows/ref-rows-n107-s44.npy $BOX:$T/t1740/in/ || exit 1
  timeout 60 $S -n $BOX "cd $T/t1740 && chmod +x job1740.sh && cat tree-$C/COMMIT && cat tasks/$ENVF && grep -c '# READY1205' drive1740.py && sha256sum drive1740.py job1740.sh in/ref-rows-n107-s44.npy | cut -c1-16,65-"
  exit $?
fi
[ "$MODE" = send ] || [ "$MODE" = --held ] || { echo "send1740: stage or send"; exit 2; }
if [ "$MODE" = send ]; then
  BOX=${2:?box}; TAG=${3:?tag}; BUDGET=${4:?budget}; lane $BOX
  [ "$BUDGET" -le 570 ] || { echo "budget at most 570 s"; exit 2; }
  mkdir -p $D/jobs
  ttp occupancy $BOX --step test > $D/jobs/$TAG.gate 2>&1 || { echo "send1740: occupancy says not now: $(tail -n 1 $D/jobs/$TAG.gate | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
  exec ttp lock --timeout ${T1740_LOCK_TIMEOUT:-600} $BOX -- bash $P/t1740/swap/send1740.sh --held "$BOX" "$TAG" "$BUDGET"
fi
BOX=$2; TAG=$3; BUDGET=$4; lane $BOX
$P/harness/bin/fasth3-warm-cover $BOX > $D/jobs/$TAG.cover 2>&1 || { echo "send1740: warm-cover says not now: $(tail -n 1 $D/jobs/$TAG.cover | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
t0=$(date +%s); rc=
# the driver and the job script as they are here (a plan other than the swap clip needs the newer job script)
nice -n 19 rsync -a -c --timeout=60 -e "$S" $P/t1740/swap/drive1740.py $P/t1740/swap/job1740.sh $P/t1740/swap/split1740.sh $BOX:$T/t1740/ || { echo "send1740: scripts not copied" | tee $D/jobs/$TAG.log; exit 1; }
CALL="bash $T/t1740/job1740.sh flash $TAG $BUDGET $LABEL $PLAN $ENVF lightx2v"; [ -z "${T1740_SPLIT:-}" ] || CALL="bash $T/t1740/split1740.sh $TAG $BUDGET $LABEL $PLAN $ENVF"  # T1740_SPLIT: one process per clip
timeout 40 $S $BOX "rm -f $T/t1740/jobs/$TAG.rc; setsid nohup bash -c '$CALL > $T/t1740/jobs/$TAG.out 2>&1; echo \$? > $T/t1740/jobs/$TAG.rc' < /dev/null > /dev/null 2>&1 & echo started" > $D/jobs/$TAG.start
grep -q started $D/jobs/$TAG.start || { echo "send1740: $TAG not started: $(tail -n 1 $D/jobs/$TAG.start | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 255; }
while [ $(date +%s) -lt $((t0 + BUDGET + 60)) ]; do
  sleep 20
  rc=$(timeout 25 $S $BOX "cat $T/t1740/jobs/$TAG.rc 2> /dev/null" 2> /dev/null | head -n 1)
  case $rc in ''|*[!0-9]*) rc= ;; *) break ;; esac
done
timeout 40 $S $BOX "cat $T/t1740/jobs/$TAG.out; echo ---- flash.log; tail -n 60 $T/t1740/jobs/$TAG/flash.log" > $D/jobs/$TAG.log 2>&1
mkdir -p $D/out
rsync -a --partial --timeout=120 -e "$S" --exclude '*.yuv' --exclude '*-part-*' $BOX:$T/t1740/out/ $D/out/ >> $D/jobs/$TAG.log 2>&1
echo "send1740: $TAG rc ${rc:-none read} after $(($(date +%s) - t0)) s on $BOX" >> $D/jobs/$TAG.log
tail -n 6 $D/jobs/$TAG.log | cut -c1-240
$P/harness/bin/fasth3-box-hours add $BOX ${T1740_TASK:-1740} $(($(date +%s) - t0)) "${T1740_WHAT:-latent swap: LightX2V 4 s as served, its final rows kept, and the final rows of the reference through the device decode} (job $TAG)" > /dev/null 2>&1
exit ${rc:-255}
