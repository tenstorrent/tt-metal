#!/bin/bash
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
PY="$Q/venv/bin/python -I"; K=$Q/bin1843; C=$Q/cmp; mkdir -p $C; echo $$ > $Q/watch.pid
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
  if [ ! -e $C/OK-f1abf16 ] && has $A16 2; then
    cmpb f1-dev-vs-abf16.txt $A16/blocks-f1 $DEV/blocks-f1 --points $DEV/points.json
    $PY $K/cmpscal1843.py $A16/blocks-f2 $DEV/blocks-f2 > $C/f2-scal-dev-vs-abf16.txt 2> $C/f2-scal.err
    cmpb f2-in-dev-vs-abf16.txt $A16/blocks-f2 $DEV/blocks-f2 --points $DEV/points.json --only 'proj_in|packed|inputs|context_embedder|token_refiner|temb'
    tab T-f1-dev-vs-abf16.txt $C/f1-dev-vs-abf16.txt; touch $C/OK-f1abf16; say "stage f1abf16 done"
  fi
  if [ ! -e $C/OK-f1afp32 ] && [ -e $C/OK-f1abf16 ] && has $A32 2; then
    cmpb f1-abf16-vs-afp32.txt $A32/blocks-f1 $A16/blocks-f1
    cmpb f1-dev-vs-afp32.txt $A32/blocks-f1 $DEV/blocks-f1 --points $DEV/points.json
    tab T-f1-dev-vs-abf16.txt $C/f1-dev-vs-abf16.txt $C/f1-abf16-vs-afp32.txt
    tab T-f1-dev-vs-afp32.txt $C/f1-dev-vs-afp32.txt $C/f1-abf16-vs-afp32.txt
    $PY $K/cmpscal1843.py $A32/blocks-f2 $DEV/blocks-f2 > $C/f2-scal-dev-vs-afp32.txt 2>> $C/f2-scal.err
    cmpb f2-in-dev-vs-afp32.txt $A32/blocks-f2 $DEV/blocks-f2 --points $DEV/points.json --only 'proj_in|packed|inputs|context_embedder|token_refiner|temb'
    touch $C/OK-f1afp32; say "stage f1afp32 done"
  fi
  if [ ! -e $C/OK-ref2 ] && { has $A16 3 || ! alive $A16; }; then
    $PY $K/cmpref1843.py ref-text-s42-fp32 $A16 > $C/.ref2.txt 2> $C/ref2.err; mv $C/.ref2.txt $C/ref-bf16-vs-fp32-f2.txt
    cmpb f2-dev-vs-abf16.txt $A16/blocks-f2 $DEV/blocks-f2 --points $DEV/points.json
    tab T-f2-dev-vs-abf16.txt $C/f2-dev-vs-abf16.txt; touch $C/OK-ref2; say "stage ref2 done"
  fi
  if [ ! -e $C/OK-f2afp32 ] && [ -e $C/OK-ref2 ] && { has $A32 3 || ! alive $A32; } && [ -d $A32/blocks-f2 ]; then
    cmpb f2-abf16-vs-afp32.txt $A32/blocks-f2 $A16/blocks-f2
    cmpb f2-dev-vs-afp32.txt $A32/blocks-f2 $DEV/blocks-f2 --points $DEV/points.json
    tab T-f2-dev-vs-afp32.txt $C/f2-dev-vs-afp32.txt $C/f2-abf16-vs-afp32.txt
    tab T-f2-dev-vs-abf16.txt $C/f2-dev-vs-abf16.txt $C/f2-abf16-vs-afp32.txt
    touch $C/OK-f2afp32; say "stage f2afp32 done"
  fi
  for n in dev-hifi4 dev-aprompt; do
    [ -e $C/OK-arm-$n ] || { arm $n && { touch $C/OK-arm-$n; say "stage arm-$n done"; }; }
  done
  if [ ! -e $C/OK-refend ] && ! alive $A16; then
    $PY $K/cmpref1843.py ref-text-s42-fp32 $A16 > $C/.refend.txt 2> $C/refend.err; mv $C/.refend.txt $C/ref-bf16-vs-fp32-end.txt
    touch $C/OK-refend; say "stage refend done"
  fi
  [ -e $C/OK-refend ] && [ -e $C/OK-f2afp32 ] && [ -e $C/OK-arm-dev-hifi4 ] && [ -e $C/OK-arm-dev-aprompt ] && break
  sleep 45
done
say "watch ends"; rm -f $Q/watch.pid
