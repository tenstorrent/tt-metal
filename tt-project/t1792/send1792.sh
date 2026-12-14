#!/bin/bash
# send1792.sh [stage|send|start CASE|status]: the stage of task 1792's authors' CPU renders and its way to yyz2-c21u08.
#   stage        build the local stage folder with MANIFEST.sha256 (after prep1792.sh ended with PREP-DONE)
#   send         copy it to the box (ttp copy rsync, no --delete: the venv and the renders on the box stay)
#   start CASE   start job1792.sh CASE (text|fl) detached on the box, unless one of ours runs there already
#   status       one line per case: saved forwards, DONE, the job's rc, the last log line
# Each call that touches the box runs under `ttp lock --cpu yyz2-c21u08 --` (CPU only, no chip access).
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; D=/home/smarton/fasth3/data/flash-authors-ref
S=/home/smarton/fasth3/data/t1446/stage-bean/yyz2-c28u02/fasth3-ref1446   # the reviewed files of task 1446's rig
ST=$D/stage/fasth3-t1792; A=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-t1792
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20"
case ${1:-} in
stage)
  [ -e $D/text-text-s42/TEXT-DONE ] && [ -e $D/text-fl-s42/TEXT-DONE ] || { echo "prep1792.sh has not finished"; exit 1; }
  rm -rf $ST.new; mkdir -p $ST.new/bin $ST.new/in $ST.new/seed/text $ST.new/seed/fl
  cp $R/tt-project/t1517/ref1517.py $X/job1792.sh $X/guard1792.sh $X/queue1792.sh $ST.new/bin/
  cp $S/bin/requirements-ref.txt $S/bin/SHA256SUMS.h3-parts $S/bin/SHA256SUMS.fl2va_bf16 $S/bin/modular_model_index.json $ST.new/bin/
  for f in requirements-ref.txt SHA256SUMS.h3-parts SHA256SUMS.fl2va_bf16; do cmp $ST.new/bin/$f $R/tt-project/t1446/bean/$f; done
  rsync -a --exclude .git $S/src-flash $ST.new/; cp $S/src-flash.commit $ST.new/
  cp $D/in/st1-prompt.txt $D/in/ex4-prompt.txt $D/in/first.png $D/in/last.png $ST.new/in/
  for c in text fl; do
    mkdir -p $ST.new/noise-$c-s42; cp $D/noise-$c-s42/*.pt $D/noise-$c-s42/noise.json $ST.new/noise-$c-s42/
    cp $D/text-$c-s42/text-state.* $ST.new/seed/$c/
  done
  (cd $ST.new && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
  rm -rf $ST.old; [ -e $ST ] && mv $ST $ST.old; mv $ST.new $ST; rm -rf $ST.old
  echo "stage $ST: $(grep -c . $ST/MANIFEST.sha256) files, $(du -sm $ST | cut -f1) MB, src-flash at $(cat $ST/src-flash.commit)" ;;
send)
  ttp copy -- rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" $ST/ $A:$T/
  timeout 120 $SSH $A "cd $T && sha256sum -c --quiet MANIFEST.sha256 && echo 'box copy matches the manifest' && df -h /mnt/raid | tail -1" ;;
start)
  C=${2:?text or fl}
  timeout 60 $SSH $A "mkdir -p $T/detach && cd $T/detach && { for p in $T/ref-*-s42/pid; do [ -e \$p ] && [ -d /proc/\$(cat \$p) ] && { echo \"a render of ours runs already: \$p\"; exit 7; }; done; true; } && rm -f ref-$C.rc && { setsid nohup bash -c ': ref1517.py of fasth3-t1792; bash $T/bin/job1792.sh $C >> ref-$C.log 2>&1; echo \$? > ref-$C.rc' > /dev/null 2>&1 < /dev/null & } && echo started $C" ;;
queue)
  timeout 60 $SSH $A "mkdir -p $T/detach && cd $T/detach && { [ -e queue.pid ] && [ -d /proc/\$(cat queue.pid) ] && { echo 'the queue runs already'; exit 7; }; for p in $T/ref-*/pid; do [ -e \$p ] && [ -d /proc/\$(cat \$p) ] && { echo \"a render of ours runs already: \$p\"; exit 7; }; done; true; } && rm -f queue.rc && { JOBS='${2:-text:6 fl:6 text:4 fl:4}' setsid nohup bash $T/bin/queue1792.sh > queue.out 2>&1 < /dev/null & } && sleep 2 && cat queue.pid && tail -1 queue.log" ;;
qstatus)
  timeout 60 $SSH $A "cd $T 2>/dev/null || { echo 'no folder'; exit 0; }; for d in ref-text-s42 ref-fl-s42 ref-text-s42-f4 ref-fl-s42-f4; do echo \"\$d: forwards \$(ls \$d/forward??.pt 2>/dev/null | wc -l) done \$(ls \$d/DONE 2>/dev/null | wc -l)\"; done; tail -3 detach/queue.log 2>/dev/null; echo \"queue rc \$(cat detach/queue.rc 2>/dev/null || echo -)\"; ls -t detach/ref-*.log 2>/dev/null | head -1 | xargs -r tail -1 | cut -c1-200; uptime | sed 's/.*load/load/'" ;;
status)
  timeout 60 $SSH $A "cd $T 2>/dev/null || { echo 'no folder'; exit 0; }; for c in text fl; do echo \"\$c: forwards \$(ls ref-\$c-s42/forward??.pt 2>/dev/null | wc -l) done \$(ls ref-\$c-s42/DONE 2>/dev/null | wc -l) rc \$(cat detach/ref-\$c.rc 2>/dev/null || echo -) | \$(tail -c 400 detach/ref-\$c.log 2>/dev/null | tr '\r' '\n' | tail -n 1 | cut -c1-160)\"; done; uptime | sed 's/.*load/load/'" ;;
*) echo "usage: send1792.sh stage|send|start CASE|status"; exit 2 ;;
esac
