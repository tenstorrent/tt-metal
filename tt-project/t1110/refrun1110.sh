#!/bin/bash
# t1110: the fp32 torch reference of one cell of the device control, end to end. A finished step is skipped on a rerun,
# and `run` resumes after its last saved forward (fwd<i>.pt) and block.
#   refrun1110.sh <cell>      e.g. 8s-448x256 (seed 42) or 10s-448x256-s44 (seed 44)
#   T1110_REF_ARM=turbo: the same reference with the plain Turbo file (17:05 PST update), output in ref-turbo-<cell>/. Its
#   inputs (start frame, prompt, start noise) are the Mystic job's dumps in dev/: they do not depend on the weights. Its
#   last step decodes the Turbo device clip's final rows (dev-turbo/) when the Turbo control rendered the cell.
# Steps: encode (fp32 Qwen3-VL, the device's prepared start frame and prompt) -> run, one forward a step (fp32 Mystic
# 0.25, exact attention, the device's start noise, 8 Euler forwards) -> decode through the fp32 torch VAE -> the export
# -> strip and bgkept; last, the device's own final rows through the same torch VAE. After forward 1 (and each forward
# named in T1110_PREVIEWS) the forward's clean-clip prediction is decoded the same way: a preview of where the run goes
# (22-frame smoke test: forward 1's prediction has PCC 0.98 with the final rows), hours before the clip itself.
# Every step under fasth3-cpu (one process, 4 threads, cores 16-23); another script's step can take a turn between two.
set -u
c=$1
R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/t1110; DATA=/home/smarton/fasth3/data/t1110; DEV=$DATA/dev; O=$DATA/ref-$c
ARM=${T1110_REF_ARM:-mystic025}; CK=v1tm025; DEVROWS=$DEV
case $ARM in mystic025) ;; turbo) CK=v1t; O=$DATA/ref-turbo-$c; DEVROWS=$DATA/dev-turbo ;; *) echo "arm $ARM?"; exit 2 ;; esac
OUT=/home/smarton/fasth3/private/fine-noise/repaint-reference
CPU=$R/tt-project/harness/bin/fasth3-cpu
PREVIEWS=${T1110_PREVIEWS:-1}
LAST=${T1110_LAST:-8}  # T1110_LAST=1: only forward 1 and its preview (a cell whose 8 forwards take a day)
len=${c%%-*}; rest=${c#*-}; size=${rest%%-*}; w=${size%x*}; h=${size#*x}
case $len in 10s) f=243 ;; 8s) f=192 ;; 6s) f=158 ;; 4s) f=107 ;; *) echo "$c: length?"; exit 2 ;; esac
seed=42; case $c in *-s44) seed=44 ;; esac
source $R/python_env/bin/activate
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$DATA/tmp
mkdir -p $O $OUT/clips $OUT/strips
cd $R
A="--pr /home/smarton/fasth3/data/t1029/src/diffusers-pr14355 --tree $DATA/tree-2c54fa19e0ee --frames $f --width $w --height $h --threads 4 --pool 4"
step() {
  local name=$1; shift
  [ ! -e $O/$name.done ] || return 0
  echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $name starts"
  "$@" >> $O/$name.log 2>&1 || { echo "$name failed: $(tail -3 $O/$name.log)"; exit 1; }
  touch $O/$name.done
  ttp progress report result --key "ref-$ARM-$c-$name" "reference $ARM $c: $name done" > /dev/null 2>&1 || true
}
look() {  # the strip and the bgkept line of one export
  local clip=$1 b; b=$(basename $clip .mp4)
  step strip-$b $CPU bash $D/strip1110.sh $clip $OUT/strips/$b.png $(( w < 672 ? w : 672 ))
  grep -q "\"$b.mp4\"" $OUT/bgkept.jsonl 2>/dev/null || $CPU python -I $D/bgkept.py $clip >> $OUT/bgkept.jsonl
}
clip() {  # rows file -> frames through the torch VAE -> the export -> strip and bgkept
  local name=$1 rows=$2 mp4=$3
  step decode-$name $CPU python $D/ref1110.py decode $A --rows-file $rows --out $O/$name.rgb.npy
  step mp4-$name $CPU python $D/ref1110.py mp4 $A --rgb $O/$name.rgb.npy --out $mp4
  look $mp4
  rm -f $O/$name.rgb.npy
}
step encode $CPU python $D/ref1110.py encode $A --prompt-file $DATA/in/prompt-video.txt --key $DEV/$c.key0.png \
  --source $DATA/in/first.jpg --dev $DEV/$c --out $O/embeds.pt
for k in 1 2 3 4 5 6 7 8; do
  [ $k -le $LAST ] || break
  step run-f$k $CPU python $D/ref1110.py run $A --ckpt /home/sulphur/models/v1/$CK.safetensors --embeds $O/embeds.pt \
    --key $DEV/$c.key0.png --dev $DEV/$c --seed $seed --stop-after $k --out $O
  case " $PREVIEWS " in *" $k "*)
    [ $k -lt 8 ] || continue
    before=$O/fwd$((k - 1)).pt; [ $k -gt 1 ] || before=$O/start.pt
    step x0-f$k $CPU python $D/ref1110.py x0 $A --a $before --b $O/fwd$k.pt --i $k --out $O/x0_f$k.pt
    clip x0-f$k $O/x0_f$k.pt $OUT/clips/ref-fp32torch-$ARM-exact-$c-prediction-f$k.mp4 ;;
  esac
done
[ $LAST -ge 8 ] || { echo "$(TZ=America/Los_Angeles date '+%H:%M PST') reference $ARM $c: stopped after forward $LAST as asked (T1110_LAST)"; touch $O/last$LAST.done; exit 0; }
[ -e $O/final.pt ] || { echo "no final.pt after forward 8: $(tail -3 $O/run-f8.log)"; exit 1; }
clip ref $O/final.pt $OUT/clips/ref-fp32torch-$ARM-exact-$c.mp4
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') reference $ARM $c done"
touch $O/ref.done
# the device's own final rows through the torch VAE: the device VAE taken out of the comparison
[ ! -s $DEVROWS/$c.rows.pt ] || clip dev $DEVROWS/$c.rows.pt $OUT/clips/dev-latents-torchvae-$ARM-dense-$c.mp4
touch $O/all.done
