#!/bin/bash
# stage-d35-1792.sh d35|c21: order o900 (the owner's agent, msg 5601, update of 20:07 PST 12-13): a second authors'
# render queue on yyz2-d35u02, CPU only.
#   d35  builds a stage copy with the current box scripts, sends it to yyz2-d35u02:/mnt/raid/smarton/fasth3-t1792,
#        checks it against its manifest and starts queue2-1792.sh there (CPUs 32-55, 24 threads, nice 19; the lane's
#        weights are read in place and hashed by job1792.sh): JOBS2, default "fl:4:float32 text:4:bfloat16".
#   c21  on yyz2-c21u08: puts fl:4 into defer (the second queue took it) and restarts the waiting after1792.sh with
#        NS=6 (the 4-step bf16 control went to the second queue). Never touches a render.
# Each step runs under its box's lock: ttp lock --cpu <box> -- bash stage-d35-1792.sh <step>
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; D=/home/smarton/fasth3/data/flash-authors-ref
T=/mnt/raid/smarton/fasth3-t1792; TTP=$R/tt-project/harness/bin/ttp
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20"; RS="ssh -o BatchMode=yes -o ConnectTimeout=20"
case ${1:?d35 or c21} in
d35)
  B=yyz2-d35u02; L=/mnt/raid/smarton/fasth3-d35u02; JOBS2=${JOBS2:-fl:4:float32 text:4:bfloat16}
  ST=$D/stage/fasth3-t1792; S2=$D/stage-d35/fasth3-t1792
  for f in job1792.sh queue2-1792.sh guard1792.sh; do bash -n $X/$f; done
  rm -rf $D/stage-d35; mkdir -p $D/stage-d35; cp -a $ST $S2
  for f in job1792.sh queue2-1792.sh guard1792.sh cmpref1792.py; do cp $X/$f $S2/bin/$f; done
  for o in transformer-dtype yield-cmd block-progress steps noise-dir; do grep -q -- "--$o" $S2/bin/ref1517.py || { echo "STOP: the staged ref1517.py has no --$o"; exit 8; }; done
  (cd $S2 && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
  timeout 60 $SSH $B "[ ! -e $T ] || { echo 'STOP: the folder exists already'; exit 7; }; mkdir -p $T && df -h --output=avail /mnt/raid | tail -1"
  $TTP copy -- rsync -a -e "$RS" $S2/ $B:$T/
  timeout 300 $SSH $B "set -e; cd $T; sha256sum -c --quiet MANIFEST.sha256; echo 'box copy matches the manifest'
    mkdir -p detach; cd detach
    { LANE=$L CPUS=32-55 THREADS=24 JOBS2='$JOBS2' setsid nohup bash $T/bin/queue2-1792.sh > queue2.out 2>&1 < /dev/null & }
    sleep 25; echo \"queue pid \$(cat queue.pid)\"; tail -2 queue.log; tail -c 500 ref-*.log | tr '\r' '\n' | tail -3 | cut -c1-200" ;;
c21)
  A=yyz2-c21u08
  bash -n $X/after1792.sh; S=$(mktemp -d); trap 'rm -rf $S' EXIT; cp $X/after1792.sh $S/after1792.sh.new
  $TTP copy -- rsync -a -e "$RS" $S/after1792.sh.new $A:$T/bin/
  H=$(cd $S && sha256sum after1792.sh.new)
  timeout 120 $SSH $A "set -e; cd $T; Q=detach
    (cd bin && echo '$H' | sha256sum -c --quiet)
    if ! grep -qx fl:4 defer 2> /dev/null; then { cat defer 2> /dev/null || true; echo fl:4; } > defer.tmp; mv defer.tmp defer; fi
    echo \"defer: \$(tr '\n' ' ' < defer)\"
    p=\$(cat \$Q/after.pid)
    if [ -d /proc/\$p ] && grep -qa after1792.sh /proc/\$p/cmdline; then
      if [ -e \$Q/after.rc ] || ls -d ref-text-s42*-bf16 > /dev/null 2>&1; then echo 'STOP: the after script has started a render already: left alone'; exit 9; fi
      kill \$p; sleep 1; [ ! -d /proc/\$p ] || { echo 'STOP: the after script is still alive'; exit 9; }
    fi
    mv bin/after1792.sh.new bin/after1792.sh
    { NS=6 setsid nohup bash $T/bin/after1792.sh > \$Q/after.out 2>&1 < /dev/null & }
    sleep 2; echo \"after pid \$(cat \$Q/after.pid) alive \$([ -d /proc/\$(cat \$Q/after.pid) ] && echo yes || echo no)\"; tail -1 \$Q/after.log
    tail -2 \$Q/queue.log; tail -c 300 \$Q/ref-text-f4.log | tr '\r' '\n' | tail -1 | cut -c1-200; ls ref-text-s42-f4/forward??.pt 2> /dev/null | wc -l; cd bin && sha256sum ref1517.py requirements-ref.txt" | tee $S/out
  # the same wrapper and package list on both queues' boxes (the second queue was staged from the local stage)
  H=$(grep -E '  (ref1517\.py|requirements-ref\.txt)$' $S/out)
  [ "$(echo "$H" | grep -c .)" = 2 ] && (cd $D/stage-d35/fasth3-t1792/bin && echo "$H" | sha256sum -c --quiet) && echo "ref1517.py and requirements-ref.txt: the same on both boxes" \
    || { echo "STOP: ref1517.py or requirements-ref.txt on yyz2-c21u08 differ from the second queue's"; exit 8; } ;;
*) echo "d35 or c21"; exit 2 ;;
esac
