#!/bin/bash
# t1110: after the per-forward device job (label ctl2): the device's forward-1 clean-clip prediction through the fp32
# torch VAE (clip, strip, bgkept: the device's early picture beside the reference's forward-1 preview), then the
# per-forward comparison tables: device against the reference (cmp-dev-ref.jsonl, every forward both have so far) and the
# device against its second render in the same job (cmp-dev-dev2.jsonl: how far two device renders of one cell differ).
#   devfwd1110.sh [cell]      default 10s-448x256-s44. A finished step is skipped; the reference table is rewritten.
# Every step under fasth3-cpu (one process a task: a step waits while the reference's forward runs, up to 32 min).
set -u
c=${1:-10s-448x256-s44}
R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/t1110; DATA=/home/smarton/fasth3/data/t1110; DEV=$DATA/dev
REF=$DATA/ref-$c; O=$DATA/devfwd-$c
OUT=/home/smarton/fasth3/private/fine-noise/repaint-reference
CPU=$R/tt-project/harness/bin/fasth3-cpu
len=${c%%-*}; rest=${c#*-}; size=${rest%%-*}; w=${size%x*}; h=${size#*x}
case $len in 10s) f=243 ;; 8s) f=192 ;; 6s) f=158 ;; 4s) f=107 ;; *) echo "$c: length?"; exit 2 ;; esac
# One turn: the whole script runs as one fasth3-cpu call (one wait for the reference's current step, at most one
# forward, instead of one wait a step: 27 steps behind 36-minute forwards would end after the reference itself).
if [ -z "${T1110_IN_TURN:-}" ]; then T1110_IN_TURN=1 exec $CPU bash $0 "$@"; fi
CPU=
source $R/python_env/bin/activate
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$DATA/tmp
[ -s $DEV/$c-fwd.fwd1.pt ] && [ -s $DEV/$c-fwd.noise.pt ] || { echo "no per-forward rows of $c-fwd in $DEV"; exit 1; }
mkdir -p $O $OUT/clips $OUT/strips
cd $R
A="--pr /home/smarton/fasth3/data/t1029/src/diffusers-pr14355 --tree $DATA/tree-2c54fa19e0ee --frames $f --width $w --height $h --threads 4 --pool 4"
step() {
  local name=$1; shift
  [ ! -e $O/$name.done ] || return 0
  echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $name starts"
  "$@" >> $O/$name.log 2>&1 || { echo "$name failed: $(tail -3 $O/$name.log)"; exit 1; }
  touch $O/$name.done
}
# the quick tables first (seconds each), then the preview's decode (about 16 min)
step cmp-dev-dev2 $CPU python $D/ref1110.py cmp $A --a $DEV/$c-fwd --b $DEV/$c-fwd2 --out $O/cmp-dev-dev2.jsonl
rm -f $O/cmp-dev-ref.done
step cmp-dev-ref $CPU python $D/ref1110.py cmp $A --a $DEV/$c-fwd --b $REF --rows-file $DEV/$c.rows.pt --out $O/cmp-dev-ref.jsonl
mp4=$OUT/clips/dev-latents-torchvae-mystic025-dense-$c-prediction-f1.mp4; b=$(basename $mp4 .mp4)
step x0-f1 $CPU python $D/ref1110.py x0 $A --a $DEV/$c-fwd.noise.pt --b $DEV/$c-fwd.fwd1.pt --i 1 --out $O/dev_x0_f1.pt
step decode-x0-f1 $CPU python $D/ref1110.py decode $A --rows-file $O/dev_x0_f1.pt --out $O/x0-f1.rgb.npy
step mp4-x0-f1 $CPU python $D/ref1110.py mp4 $A --rgb $O/x0-f1.rgb.npy --out $mp4
rm -f $O/x0-f1.rgb.npy
step strip-x0-f1 $CPU bash $D/strip1110.sh $mp4 $OUT/strips/$b.png $(( w < 672 ? w : 672 ))
grep -q "\"$b.mp4\"" $OUT/bgkept.jsonl 2>/dev/null || $CPU python -I $D/bgkept.py $mp4 >> $OUT/bgkept.jsonl
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') devfwd $c done"
touch $O/all.done
