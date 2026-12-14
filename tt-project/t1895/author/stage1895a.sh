#!/bin/bash
# stage1895a.sh base HOST | seed HOST SCENE | status HOST: the stage of task 1895's authors' CPU renders and its way
# to a box (recipe of tt-project/t1792/send1792.sh). Run on the project host after prep1895a.sh made the files.
#   base HOST        bin/ (ref1517.py, job1895a.sh, chain1895a.sh, our sha256 lists), in/ (prompts, pictures), every
#                    noise-s<seed>/ made so far, box.env of that host, MANIFEST.sha256; copied with rsync, no --delete
#   seed HOST SCENE  the scene's text state into seed/SCENE/, then SEED-SCENE.sha256 (a waiting chain starts on it)
#   status HOST      per render folder: saved forwards, DONE, exit code, last log line
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1895/author; D=/home/smarton/fasth3/data/t1895-author
B=$R/tt-project/t1446/bean; T=/mnt/raid/smarton/fasth3-t1895
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=12"; TTP=$R/tt-project/harness/bin/ttp
A=${2:?host}; ST=$D/stage/$A/fasth3-t1895
case $A in yyz2-c21u08|yyz2-d26u08) ;; *) echo "host $A is not one of this task's two boxes"; exit 2 ;; esac
case ${1:-} in
base)
  rm -rf $ST.new; mkdir -p $ST.new/bin $ST.new/in
  cp $R/tt-project/t1517/ref1517.py $X/job1895a.sh $X/chain1895a.sh $ST.new/bin/
  cp $B/SHA256SUMS.h3-parts $B/SHA256SUMS.fl2va_bf16 $ST.new/bin/
  cp /home/smarton/fasth3/data/t1446/stage-bean/yyz2-c28u02/fasth3-ref1446/bin/modular_model_index.json $ST.new/bin/
  cp $D/in/*-prompt.txt $D/in/*.png $ST.new/in/
  for n in $D/noise-s??; do
    k=${n##*-s}; mkdir -p $ST.new/noise-s$k
    cp $n/condition.pt $n/condition2.pt $n/video.pt $n/audio.pt $n/noise.json $ST.new/noise-s$k/
    (cd $ST.new/noise-s$k && sha256sum condition.pt condition2.pt video.pt audio.pt noise.json) > $ST.new/noise-s$k.sha256
  done
  cp $X/box-$A.env $ST.new/box.env
  (cd $ST.new && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
  rm -rf $ST.old; [ -e $ST ] && mv $ST $ST.old; mv $ST.new $ST; rm -rf $ST.old
  echo "stage $ST: $(grep -c . $ST/MANIFEST.sha256) files, $(du -sm $ST | cut -f1) MB"
  $TTP copy -- rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $ST/ $A:$T/
  timeout 120 $SSH $A "cd $T && sha256sum -c --quiet MANIFEST.sha256 && echo 'box copy matches the manifest' && df -h /mnt/raid | tail -1" ;;
seed)
  S=${3:?scene}; [ -e $D/text-$S/TEXT-DONE ] || { echo "no text state of $S yet"; exit 1; }
  rm -rf $D/stage/$A/seed-$S; mkdir -p $D/stage/$A/seed-$S/seed/$S
  cp $D/text-$S/text-state.pt $D/text-$S/text-state.json $D/stage/$A/seed-$S/seed/$S/
  (cd $D/stage/$A/seed-$S && sha256sum seed/$S/text-state.pt seed/$S/text-state.json > SEED-$S.sha256)
  $TTP copy -- rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $D/stage/$A/seed-$S/seed $A:$T/
  $TTP copy -- rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $D/stage/$A/seed-$S/SEED-$S.sha256 $A:$T/
  timeout 120 $SSH $A "cd $T && sha256sum -c --quiet SEED-$S.sha256 && echo 'text state of $S on $A matches'" ;;
status)
  timeout 60 $SSH $A "cd $T 2>/dev/null || { echo 'no folder'; exit 0; }; cut -d' ' -f1-3 /proc/loadavg; for d in ref-*-s4?; do [ -d \$d ] || continue; c=\${d#ref-}; echo \"\$d: forwards \$(ls \$d/forward??.pt 2>/dev/null | wc -l) done \$(ls \$d/DONE 2>/dev/null | wc -l) rc \$(cat chain-\$c.rc 2>/dev/null || echo -) alive \$([ -d /proc/\$(cat \$d/pid 2>/dev/null || echo x) ] && echo yes || echo no) | \$(tail -n 1 \$d/run.log 2>/dev/null | cut -c1-160)\"; done; ls weights.ok fetch.rc 2>/dev/null | tr '\n' ' '; tail -n 2 detach/*.log 2>/dev/null | cut -c1-200" ;;
*) echo "usage: stage1895a.sh base HOST | seed HOST SCENE | status HOST"; exit 2 ;;
esac
