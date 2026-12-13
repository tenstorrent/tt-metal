#!/bin/bash
# t1735, host side: one ErosMax job on yyz2-d35u02 under the lane lock (no broker there).
#   bash tt-project/t1735/send1735d.sh <tag> <budget s, at most 570> <label> <ref|fl> <plan> [promptfile-on-box]
# Box side job1735d.sh runs detached; its exit code is read every 20 s inside the lock hold. Log copy:
# /home/smarton/fasth3/data/t1735/jobs/<tag>.log; the box's out/<label> folder is copied back to data/t1735/out/<label>.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1735; BOX=yyz2-d35u02
T=/mnt/raid/smarton/fasth3-d35u02; S="ssh -o BatchMode=yes -o ConnectTimeout=12"
if [ "${1:-}" != --held ]; then
  TAG=${1:?tag}; BUDGET=${2:?budget}
  [ "$BUDGET" -le 570 ] || { echo "budget at most 570 s"; exit 2; }
  mkdir -p $D/jobs
  $P/t1731/gate1731.sh > $D/jobs/$TAG.gate 2>&1 || { echo "send1735d: gate1731.sh says not now: $(tail -n 1 $D/jobs/$TAG.gate | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
  exec ttp lock --timeout 600 $BOX -- bash $P/t1735/send1735d.sh --held "$@"
fi
shift; TAG=$1; BUDGET=$2; LABEL=$3; MODE=$4; PLAN=$5; PF=${6:-}
t0=$(date +%s); rc=
ENVP=; [ -n "$PF" ] && ENVP="T1735_PROMPT=$PF"
# woman pictures and the tag prompt (small files) go to the box under the hold; T1735_PICS_LOCAL names the picture folder
if [ -n "${T1735_PICS_LOCAL:-}" ]; then
  timeout 60 rsync -a -e "$S" "$T1735_PICS_LOCAL"/ $BOX:$T/t1735/$(basename $T1735_PICS_LOCAL)/ > /dev/null 2>&1 || { echo "send1735d: staging of pictures failed" | tee $D/jobs/$TAG.log; exit 255; }
  ENVP="$ENVP T1735_PICS=$T/t1735/$(basename $T1735_PICS_LOCAL)"
fi
[ -n "${T1735_PROMPT_LOCAL:-}" ] && { timeout 60 rsync -a -e "$S" "$T1735_PROMPT_LOCAL" $BOX:$T/t1735/prompt-tag.txt > /dev/null 2>&1 || { echo "send1735d: staging of prompt failed" | tee $D/jobs/$TAG.log; exit 255; }; }
timeout 40 $S $BOX "rm -f $T/jobs/job1735d-$TAG.rc; setsid nohup bash -c '$ENVP $T/bin/job1735d.sh $TAG $BUDGET $LABEL $MODE $PLAN > $T/jobs/job1735d-$TAG.log 2>&1; echo \$? > $T/jobs/job1735d-$TAG.rc' < /dev/null > /dev/null 2>&1 & echo started" > $D/jobs/$TAG.start 2>&1
grep -q started $D/jobs/$TAG.start || { echo "send1735d: $TAG not started: $(head -n 2 $D/jobs/$TAG.start | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 255; }
while [ $(date +%s) -lt $((t0 + BUDGET + 90)) ]; do
  sleep 20
  rc=$(timeout 25 $S $BOX "cat $T/jobs/job1735d-$TAG.rc 2> /dev/null" 2> /dev/null | head -n 1)
  case $rc in ''|*[!0-9]*) rc= ;; *) break ;; esac
done
timeout 40 $S $BOX "cat $T/jobs/job1735d-$TAG.log" > $D/jobs/$TAG.log 2>&1
mkdir -p $D/out/$LABEL
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $BOX:$T/t1735/out/$LABEL/ $D/out/$LABEL/ >> $D/jobs/$TAG.log 2>&1
echo "send1735d: $TAG rc ${rc:-none read} after $(($(date +%s) - t0)) s" >> $D/jobs/$TAG.log
tail -n 6 $D/jobs/$TAG.log | cut -c1-240
$P/harness/bin/fasth3-box-hours add $BOX 1735 $(($(date +%s) - t0)) "ErosMax voice-ref $LABEL (job $TAG)" > /dev/null 2>&1
exit ${rc:-255}
