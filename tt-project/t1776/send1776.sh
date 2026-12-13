#!/bin/bash
# send1776.sh: one device job of task 1776 (the audio decoder keeps the trace of each clip length) on a FastH3 lane,
# under the box's shared lock (the lanes have no broker). A copy of tt-project/t1772/send1772.sh.
#   send1776.sh stage <box> <commit> [voice]
#   send1776.sh send  <box> <commit> <tag> <budget s, at most 570> <label ending in -served> <plan>
# <box>: yyz2-c21u08 or yyz2-d30u08. <commit>: 4faae95565f6 (before: the ltx-rt tip) or fbda14f1b271 (after: the
# traces kept). <plan>: the driver's tokens joined by commas; the model is the plan's first letter (l = LightX2V,
# x = ErosMax) and a plan of -v- tokens is a voice plan (task ref2va, a process of its own).
# stage: my folder <lane>/t1776 on the box: tree-<commit> = a hard-link copy of the box's staged tree of ltx-rt
#   3dba04a274bc with the files `git diff --name-only 3dba04a274bc <commit>` lists (tt-project/ left out) laid over it
#   as new files (taken from git, never from the working files; a file the commit removed is removed from the copy),
#   the driver, the job script, the env file, and the inputs under t1776/in/: cases.json and the two ex4 pictures
#   (/home/smarton/fasth3/data/t1431), with `voice` also the voice set (first.jpg, last.jpg, prompt.txt,
#   voiceA-ref.wav of /home/smarton/fasth3/private/voice-ref/set). Small files only; no weights are copied.
# send: `ttp occupancy`, then under `ttp lock --timeout 600 <box>`: stage, fasth3-warm-cover, job1776.sh started
#   detached on the box, its rc file read every 20 s, then the label's records, clips, sound rows and logs brought back
#   (no .yuv) to /home/smarton/fasth3/data/audio-traces/out/<label>/, the log to .../audio-traces/jobs/<tag>.log.
# Exit of send: the job's (0 done, 7 send again, 6 failed, 4 chips, 3 a file is missing), 75 not now, 255 not started
# or no rc read, 2 usage.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/worktrees/t1776; D=/home/smarton/fasth3/data/audio-traces
HERE=$H/tt-project/t1776; TTP=$P/harness/bin/ttp
S="ssh -o BatchMode=yes -o ConnectTimeout=12"; C=3dba04a274bc; K=a29b7b89691c
IN=/home/smarton/fasth3/data/t1431; VO=/home/smarton/fasth3/private/voice-ref/set
PIC=fa775f75695ceac3a41b5248808690089600e5eb3661428791af86c8fcee7ba9   # ex4-first.png
WAV=0dbfdfc89f57510ec534d8f334af869a8a46216ce98e475705cc9ec483fba49c   # voiceA-ref.wav
lane() {
  case $1 in
  yyz2-c21u08) T=/mnt/raid/smarton/fasth3-c21u08; BASE=t1757/tree-$C ;;
  yyz2-d30u08) T=/mnt/raid/smarton/fasth3-d30u08; BASE=tree-$C ;;
  *) echo "send1776: $1 is not a lane this script knows"; exit 2 ;;
  esac
}
commit() {
  case $1 in
  4faae95565f6|fbda14f1b271) N=$1; ENVF=served-$N-$K.env; G=$D/stage/$N ;;
  *) echo "send1776: commit 4faae95565f6 (before) or fbda14f1b271 (after), not '$1'"; exit 2 ;;
  esac
}
MODE=${1:?stage or send}
if [ "$MODE" = stage ]; then
  BOX=${2:?box}; commit "${3:?commit}"; VOICE=${4:-}; lane $BOX
  rm -rf $G/over; mkdir -p $G/over $G/tasks || exit 1
  printf 'T1593_TREE=tree-%s\nT1700_BUILD=%s\n' $N $K > $G/tasks/$ENVF
  # the files of the commit that differ from the staged tree, taken from git (never from the working files)
  git -C $H diff --name-only --diff-filter=d $C $N -- . ':!tt-project' > $G/over.list || exit 1
  git -C $H diff --name-only --diff-filter=D $C $N -- . ':!tt-project' > $G/gone.list || exit 1
  while IFS= read -r f; do
    mkdir -p "$G/over/$(dirname "$f")"; git -C $H show "$N:$f" > "$G/over/$f" || exit 1
  done < $G/over.list
  echo $N > $G/over/COMMIT
  # the hard-link copy is made beside the tree and renamed, so a tree that is there is whole
  timeout 180 $S -n $BOX "set -e; mkdir -p $T/t1776/in/frames $T/t1776/in/voice $T/t1776/tasks $T/t1776/out $T/t1776/jobs $T/t1776/stop
    if [ ! -d $T/t1776/tree-$N ]; then rm -rf $T/t1776/tree-$N.part; cp -al $T/$BASE $T/t1776/tree-$N.part; mv $T/t1776/tree-$N.part $T/t1776/tree-$N; fi" || exit 1
  RS=(nice -n 19 rsync -a -c --partial --timeout=120 -e "$S")
  # no --inplace: rsync writes a new file and renames it, so the base tree's hard-linked file stays as it is
  "${RS[@]}" $G/over/ $BOX:$T/t1776/tree-$N/ || exit 1
  # a file the commit removed: only the copy's name goes, the base tree keeps its own
  timeout 60 $S $BOX "cd $T/t1776/tree-$N && xargs -r -d '\n' rm -f --" < $G/gone.list || exit 1
  "${RS[@]}" $HERE/drive1776.py $HERE/job1776.sh $BOX:$T/t1776/ || exit 1
  "${RS[@]}" $G/tasks/$ENVF $BOX:$T/t1776/tasks/ || exit 1
  "${RS[@]}" $IN/cases.json $BOX:$T/t1776/in/ || exit 1
  "${RS[@]}" $IN/frames/ex4-first.png $IN/frames/ex4-last.png $BOX:$T/t1776/in/frames/ || exit 1
  VS=true
  if [ "$VOICE" = voice ]; then
    "${RS[@]}" $VO/first.jpg $VO/last.jpg $VO/prompt.txt $VO/voiceA-ref.wav $BOX:$T/t1776/in/voice/ || exit 1
    VS="sha256sum in/voice/voiceA-ref.wav | cut -c1-64"
  fi
  (cd $G/over && xargs -d '\n' sha256sum COMMIT < $G/over.list) > $G/over.sha || exit 1
  timeout 60 $S $BOX "cd $T/t1776 && chmod +x job1776.sh && echo tree-commit \$(cat tree-$N/COMMIT) base \$(cut -c1-12 $T/$BASE/COMMIT) && cat tasks/$ENVF && grep -c '# READY1205' drive1776.py && sha256sum in/frames/ex4-first.png | cut -c1-64 && $VS && cd tree-$N && sha256sum -c --quiet - && echo overlay-ok" < $G/over.sha
  exit $?
fi
[ "$MODE" = send ] || [ "$MODE" = --held ] || { echo "send1776: stage or send"; exit 2; }
BOX=${2:?box}; commit "${3:?commit}"; TAG=${4:?tag}; BUDGET=${5:?budget}; LABEL=${6:?label}; PLAN=${7:?plan}; lane $BOX
case $TAG in *[!A-Za-z0-9_-]*) echo "send1776: tag of letters, digits, _ and -"; exit 2 ;; esac
case $BUDGET in *[!0-9]*) echo "send1776: budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -le 570 ] || { echo "budget at most 570 s"; exit 2; }
case $LABEL in *[!a-z0-9-]*|-*) echo "send1776: label of a-z, 0-9 and -"; exit 2 ;; *-served) ;; *) echo "send1776: the label ends in -served"; exit 2 ;; esac
case $PLAN in *[!a-z0-9,-]*) echo "send1776: plan of tokens joined by commas"; exit 2 ;; esac
case $PLAN in l*) MODEL=lightx2v ;; x*) MODEL=erosmax ;; *) echo "send1776: the plan starts with l (LightX2V) or x (ErosMax)"; exit 2 ;; esac
VOICE=; case ,$PLAN, in *-v-s4*) VOICE=voice ;; esac
mkdir -p $D/jobs $D/out/$LABEL || exit 1
if [ "$MODE" = send ]; then
  $TTP occupancy $BOX --step test > $D/jobs/$TAG.gate 2>&1 || { echo "send1776: occupancy says not now: $(tail -n 1 $D/jobs/$TAG.gate | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
  exec $TTP lock --timeout ${T1776_LOCK_TIMEOUT:-600} $BOX -- bash $HERE/send1776.sh --held "$BOX" "$N" "$TAG" "$BUDGET" "$LABEL" "$PLAN"
fi
# staged in the same hold (seconds: a hard-link copy and a few small files), so the job never starts on a half-staged tree
bash $HERE/send1776.sh stage $BOX $N $VOICE > $D/jobs/$TAG.stage 2>&1
grep -q overlay-ok $D/jobs/$TAG.stage && grep -q "^tree-commit $N base" $D/jobs/$TAG.stage && grep -q $PIC $D/jobs/$TAG.stage &&
  { [ -z "$VOICE" ] || grep -q $WAV $D/jobs/$TAG.stage; } ||
  { echo "send1776: staging failed: $(tail -n 2 $D/jobs/$TAG.stage | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 255; }
$P/harness/bin/fasth3-warm-cover $BOX > $D/jobs/$TAG.cover 2>&1 || { echo "send1776: warm-cover says not now: $(tail -n 1 $D/jobs/$TAG.cover | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
t0=$(date +%s); rc=
CALL="bash $T/t1776/job1776.sh flash $TAG $BUDGET $LABEL $PLAN $ENVF $MODEL"
timeout 40 $S $BOX "rm -f $T/t1776/jobs/$TAG.rc; setsid nohup bash -c '$CALL > $T/t1776/jobs/$TAG.out 2>&1; echo \$? > $T/t1776/jobs/$TAG.rc' < /dev/null > /dev/null 2>&1 & echo started" > $D/jobs/$TAG.start
grep -q started $D/jobs/$TAG.start || { echo "send1776: $TAG not started: $(tail -n 1 $D/jobs/$TAG.start | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 255; }
while [ $(date +%s) -lt $((t0 + BUDGET + 30)) ]; do   # the job ends itself within its budget; this only reads its rc
  sleep 20
  rc=$(timeout 25 $S $BOX "cat $T/t1776/jobs/$TAG.rc 2> /dev/null" 2> /dev/null | head -n 1)
  case $rc in ''|*[!0-9]*) rc= ;; *) break ;; esac
done
timeout 40 $S $BOX "cat $T/t1776/jobs/$TAG.out; echo ---- flash.log; tail -n 60 $T/t1776/jobs/$TAG/flash.log" > $D/jobs/$TAG.log 2>&1
rsync -a --partial --timeout=120 -e "$S" --exclude '*.yuv' --exclude '*-part-*' $BOX:$T/t1776/out/$LABEL/ $D/out/$LABEL/ >> $D/jobs/$TAG.log 2>&1
echo "send1776: $TAG rc ${rc:-none read} after $(($(date +%s) - t0)) s on $BOX (label $LABEL, tree $N, $MODEL${VOICE:+ voice})" >> $D/jobs/$TAG.log
tail -n 6 $D/jobs/$TAG.log | cut -c1-240
exit ${rc:-255}
