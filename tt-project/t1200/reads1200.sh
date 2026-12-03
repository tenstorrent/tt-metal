#!/bin/bash
# reads1200.sh: model-free. Reads each clip chain a posts (flips f1-f3, second seed e42 and d42) with read1200.sh,
# one at a time (fasth3-cpu holds one place a task), so a model run finds the numbers, crops and sheets ready.
# A clip counts as posted once s3hfc.results has its "<label>: clip" line. Ends when chain a has ended and every
# posted clip is read, or after 10 h. Starts and stops no job; opens clips only.
#   ttp detach reads1200 --idle-ok "waits on chain a's clips" --step none -- bash tt-project/t1200/reads1200.sh <chain a's .rc>
set -u
D=/home/smarton/fasth3/tt-metal/tt-project/t1200; O=/home/smarton/fasth3/private/sulphur3/hf8-cause; ARC=${1:?chain a rc path}
label() {
  case $1 in
    f1) echo "ltx-rt like main, dynamic length off (ours)" ;;
    f2) echo "ltx-rt like main, attention matmuls accurate (ours)" ;;
    f3) echo "ltx-rt like main, matmul fidelities HiFi4 (ours)" ;;
    e42) echo "tt-metal main, seed 42" ;;
    d42) echo "ltx-rt all off, seed 42" ;;
  esac
}
clip() { case $1 in f?) echo s3hf-ex4s-10-f8-$1-s44 ;; e42) echo s3hf-ex4s-10-f8-e-s42 ;; d42) echo s3hf-ex4s-10-f8-d42-s42 ;; esac; }
n=0
while :; do
  left=0
  for v in f1 f2 f3 e42 d42; do
    [ -e $O/read/$v.done ] && continue
    grep -q "^s3hf\.$v: clip " $D/s3hfc.results 2>/dev/null || { left=$((left + 1)); continue; }
    c=$O/$(clip $v).mp4
    if [ $v = d42 ] || [ $v = e42 ]; then  # the second seed's legs are read against the seed-42 main clip
      MAIN1200=$O/$(clip e42).mp4 OURS1200=$O/$(clip e42).mp4 bash $D/read1200.sh $v $c "$(label $v)"
    else
      bash $D/read1200.sh $v $c "$(label $v)"
    fi
    [ -e $O/read/$v.done ] || { echo "reads1200: $v read left no done file"; echo "rc=9 no done file" > $O/read/$v.done; }
  done
  [ $left = 0 ] && { echo "reads1200: every clip read"; exit 0; }
  [ -e "$ARC" ] && { echo "reads1200: chain a ended ($(cat $ARC)); $left clips never posted"; exit 0; }
  n=$((n + 1)); [ $n -le 600 ] || { echo "reads1200: 10 h, $left clips not posted"; exit 75; }
  sleep 60
done
