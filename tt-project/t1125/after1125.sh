#!/bin/bash
# after1125.sh twr|ref
# CPU readings of task #1125 once their inputs exist, so the next wake reads small text files:
#   twr  waits for the twin chain's rc file, then cmp1125.py (twins against R2 as far as R2 has got) and look1124.py
#        (the model accuracy method's first readings) on the twin clips
#   ref  waits for the hedgehog reference's done.json, then look1124.py on its frames against the start picture, and
#        cmp1125.py again (all forwards and the final latent now exist)
# Output: /home/smarton/fasth3/private/turbo-sampler/reference/{cmp-<when>.txt,look-<when>.txt,look/}
# Launch: ttp detach --idle-ok "waits on the twin chain / the CPU reference" aft-<what> -- bash after1125.sh <what>
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1125; D=$P/t1125
S=/home/smarton/fasth3/private/turbo-sampler/reference; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
WHAT=${1:?twr or ref}; TW=$R/out/v1t.r; PIC=$R/frames/ex4-first-448x256.png
mkdir -p $S/look $R/tmp; cd $R/tmp || exit 3
cpu() { $P/harness/bin/fasth3-cpu "$@"; }
looks() {  # <text file> [--picture F] NAME=SOURCE ...
  local out=$1; shift
  [ $# -gt 0 ] || return 0
  cpu $PY -I $P/t1124/look1124.py --out $S/look "$@" >> $out 2>&1 || echo "look rc=$?" >> $out
}
twins() {  # <text file>: the method's readings of the twin clips, start-frame clips against the picture
  local out=$1 t=() x=() j n
  for j in $TW/*.json; do
    [ -e "$j" ] && [ -e "${j%.json}.yuv" ] || continue
    n=$(basename $j .json)
    case $n in *-ex4r-*) x+=("$n=$j") ;; *) t+=("$n=$j") ;; esac
  done
  looks $out --picture $PIC "${x[@]}"
  looks $out "${t[@]}"
}
case $WHAT in
twr)
  while [ ! -e $P/state/runs/4134/twr.rc ]; do sleep 30; done
  cpu $PY -I $D/cmp1125.py $TW $S/cmp-twr.txt > $S/cmp-twr.log 2>&1 || echo "cmp rc=$?" >> $S/cmp-twr.log
  : > $S/look-twr.txt; twins $S/look-twr.txt ;;
ref)
  while [ ! -e $R/ref/ex4-s44/done.json ]; do sleep 30; done
  : > $S/look-ref.txt; looks $S/look-ref.txt --picture $PIC R2-ex4=$R/ref/ex4-s44/frames
  cpu $PY -I $D/cmp1125.py $TW $S/cmp-ref.txt > $S/cmp-ref.log 2>&1 || echo "cmp rc=$?" >> $S/cmp-ref.log ;;
*) echo "after1125.sh twr|ref"; exit 2 ;;
esac
echo "[after $WHAT] $(date '+%F %T') ended"
