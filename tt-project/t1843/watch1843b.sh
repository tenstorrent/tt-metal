#!/bin/bash
# watch1843b.sh: the same helpers, for the later arms dev-hifi4x (HiFi4, no approximate math mode, the authors' prompt rows) and dev-mid (default arm, with each block's state after the attention half).
# Task 1843, on the box: run each compare once its inputs are complete (CPU only, nice 19, 4 threads; no device).
#   nohup setsid nice -n 19 bash bin1843/watch1843.sh > watch.log 2>&1 &     (pid in watch.pid; ends by itself, 6 h at most)
# Stages, each done once (marker cmp/OK-<stage>):
#   f1abf16  the authors' bf16 forward 1 is complete: device forward 1 against it, all slots; then forward-2 scalars
#   f1afp32  the authors' fp32 block run has forward 1: the bf16 yardstick of forward 1, device against fp32, tables
#   ref2     the authors' bf16 run has forward 2: bf16 against fp32 by forward (cmpref); device forward 2 against bf16
#   f2afp32  the fp32 block run has forward 2: the yardstick of forward 2, device forward 2 against fp32, tables
#   arm-<n>  a device arm (dev-hifi4, dev-aprompt) has ended: its forwards against the authors' bf16 and fp32 blocks
#   refend   the authors' bf16 run has ended: cmpref over all forwards
set -u
Q=/mnt/raid/smarton/fasth3-t1843; cd $Q || exit 2
PY="$Q/venv/bin/python -I"; K=$Q/bin1843; C=$Q/cmp; mkdir -p $C; echo $$ > $Q/watchb.pid
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
A16=ref-text-s42-bf16; A32=blk-text-s42-fp32; DEV=dev-blocks; END=$(( $(date +%s) + 21600 ))
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
has() { grep -q "\"stage\": \"block\", \"forward\": $2," $1/progress.jsonl 2> /dev/null; }  # forward $2 has started
alive() { kill -0 "$(cat $1/pid 2> /dev/null)" 2> /dev/null; }
cmpb() { out=$1; shift; $PY $K/cmpblk1843.py "$@" > $C/.$out 2> $C/$out.err; mv $C/.$out $C/$out; say "$out: $(grep -c . $C/$out) lines, $(grep -c . $C/$out.err) of stderr"; }
tab() { out=$1; shift; $PY $K/rows1843.py "$@" > $C/.$out 2>> $C/$out.err; mv $C/.$out $C/$out; }
arm() {  # arm <name>: once it has both forwards, each against the authors' bf16 and fp32 blocks as those complete
  n=$1; [ -e $n/DONE-f2 ] || return 1; left=0
  for f in 1 2; do
    for side in abf16:$A16 afp32:$A32; do
      tag=${side%%:*}; dir=${side#*:}
      [ -e $C/f$f-$n-vs-$tag.txt ] && continue
      if { has $dir $((f + 1)) || ! alive $dir; } && [ -d $dir/blocks-f$f ]; then
        cmpb f$f-$n-vs-$tag.txt $dir/blocks-f$f $n/blocks-f$f --points $n/points.json
        y=$C/f$f-abf16-vs-afp32.txt; [ -e $y ] || y=
        tab T-f$f-$n-vs-$tag.txt $C/f$f-$n-vs-$tag.txt $y
      else left=1; fi
    done
  done
  return $left
}
while [ "$(date +%s)" -lt $END ]; do
  left=0
  for n in dev-hifi4x dev-mid; do
    [ -e $C/OK-arm-$n ] || { arm $n && { touch $C/OK-arm-$n; say "stage arm-$n done"; } || left=1; }
  done
  [ $left = 0 ] && break
  sleep 45
done
say "watcher b ends"
