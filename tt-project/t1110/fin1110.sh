#!/bin/bash
# t1110: after the Mystic reference's final rows (final.pt): the final-rows PCC lines (device clip against the
# reference; the reference's forward-1 prediction against its own final rows) into final-pcc.jsonl, and the sheet of
# the cell's strips, one above the other. One fasth3-cpu turn; a rerun rewrites both.
#   fin1110.sh [cell]      default 10s-448x256-s44
set -u
c=${1:-10s-448x256-s44}
R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/t1110; DATA=/home/smarton/fasth3/data/t1110; REF=$DATA/ref-$c
OUT=/home/smarton/fasth3/private/fine-noise/repaint-reference; S=$OUT/strips
if [ -z "${T1110_IN_TURN:-}" ]; then T1110_IN_TURN=1 exec $R/tt-project/harness/bin/fasth3-cpu bash $0 "$@"; fi
len=${c%%-*}; rest=${c#*-}; size=${rest%%-*}; w=${size%x*}; h=${size#*x}
case $len in 10s) f=243 ;; 8s) f=192 ;; 6s) f=158 ;; 4s) f=107 ;; *) echo "$c: length?"; exit 2 ;; esac
source $R/python_env/bin/activate
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$DATA/tmp
cd $R
A="--pr /home/smarton/fasth3/data/t1029/src/diffusers-pr14355 --tree $DATA/tree-2c54fa19e0ee --frames $f --width $w --height $h"
{
  python $D/fin1110.py $A --a $DATA/dev/$c.rows.pt --b $REF/final.pt --label "device Mystic final rows against the fp32 reference's final rows" || exit 1
  python $D/fin1110.py $A --a $REF/x0_f1.pt --b $REF/final.pt --label "the reference's forward-1 prediction against its own final rows" || exit 1
  [ ! -s $DATA/dev-turbo/$c.rows.pt ] || python $D/fin1110.py $A --a $DATA/dev-turbo/$c.rows.pt --b $REF/final.pt --label "device plain Turbo final rows against the Mystic fp32 reference's final rows (another model: how alike two renders of the cell are when the weights differ)" || exit 1
} > $OUT/final-pcc.jsonl.tmp 2> $DATA/tmp/fin1110.err || { echo "final PCC failed: $(tail -3 $DATA/tmp/fin1110.err)"; exit 1; }
mv $OUT/final-pcc.jsonl.tmp $OUT/final-pcc.jsonl
cat $OUT/final-pcc.jsonl
args=()
add() { [ ! -s "$S/$2.png" ] || args+=("$1=$S/$2.png"); }
add "blx04 device, Mystic 0.25, dense, device VAE" dev-mystic025-dense-$c
add "fp32 torch on the CPU, Mystic 0.25, exact attention, torch VAE (the reference)" ref-fp32torch-mystic025-exact-$c
add "the device's final rows through the torch VAE" dev-latents-torchvae-mystic025-dense-$c
add "the reference's prediction after forward 1 of 8 (the early preview)" ref-fp32torch-mystic025-exact-$c-prediction-f1
add "blx04 device, plain Turbo, dense, device VAE" dev-turbo-dense-$c
python -I $D/sheet1110.py $S/sheet-$c.png "${args[@]}"
