#!/bin/bash
# t1110: the fp32 torch reference of one cell of the device control, end to end. A finished step is skipped on a rerun,
# and `run` resumes after its last saved forward (fwd<i>.pt).
#   refrun1110.sh <cell>      e.g. 8s-448x256 (seed 42) or 10s-448x256-s44 (seed 44)
# Steps: encode (fp32 Qwen3-VL, the device's prepared start frame and prompt) -> run (fp32 Mystic 0.25, exact attention,
# the device's start noise, 8 Euler forwards) -> decode the reference's rows and the device's rows through the same fp32
# torch VAE -> the export -> strips and bgkept. Every step under fasth3-cpu (one process, 4 threads, cores 16-23).
set -u
c=$1
R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/t1110; DATA=/home/smarton/fasth3/data/t1110; DEV=$DATA/dev; O=$DATA/ref-$c
OUT=/home/smarton/fasth3/private/fine-noise/repaint-reference
CPU=$R/tt-project/harness/bin/fasth3-cpu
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
  ttp progress report result --key "ref-$c-$name" "reference $c: $name done" > /dev/null 2>&1 || true
}
ref=$OUT/clips/ref-fp32torch-mystic025-exact-$c.mp4; dev=$OUT/clips/dev-latents-torchvae-mystic025-dense-$c.mp4
look() {  # the strip and the bgkept line of one export
  local clip=$1 b; b=$(basename $clip .mp4)
  step strip-$b $CPU bash $D/strip1110.sh $clip $OUT/strips/$b.png $(( w < 672 ? w : 672 ))
  grep -q "\"$b.mp4\"" $OUT/bgkept.jsonl 2>/dev/null || $CPU python -I $D/bgkept.py $clip >> $OUT/bgkept.jsonl
}
# the device's own rows through the torch VAE first: short, and it proves the decode and export path before the long run
step decode-dev $CPU python $D/ref1110.py decode $A --rows-file $DEV/$c.rows.pt --out $O/dev.rgb.npy
step mp4-dev $CPU python $D/ref1110.py mp4 $A --rgb $O/dev.rgb.npy --out $dev
look $dev
step encode $CPU python $D/ref1110.py encode $A --prompt-file $DATA/in/prompt-video.txt --key $DEV/$c.key0.png \
  --source $DATA/in/first.jpg --dev $DEV/$c --out $O/embeds.pt
step run $CPU python $D/ref1110.py run $A --ckpt /home/sulphur/models/v1/v1tm025.safetensors --embeds $O/embeds.pt \
  --key $DEV/$c.key0.png --dev $DEV/$c --seed $seed --out $O
step decode-ref $CPU python $D/ref1110.py decode $A --rows-file $O/final.pt --out $O/ref.rgb.npy
step mp4-ref $CPU python $D/ref1110.py mp4 $A --rgb $O/ref.rgb.npy --out $ref
look $ref
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') reference $c done"
touch $O/all.done
