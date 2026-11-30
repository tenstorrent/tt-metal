#!/bin/bash
# t1029: the face crops of the compared 4 s clips, once each exists, through fasth3-cpu (encodes only, no model run).
#   1. after tf1029.sh's forward-4 part ($X/ready): torch forward 4 from the device's input beside the device clip
#      -> $X/deliver/face-crop-2x-4s-fwd4.mp4 (2x of the box around the seated person) and face-strip-fwd4.png
#      (3x of the head, 5 frames, torch above the device)
#   2. after post1029.sh's end ($D/parity4.ready): the free-running reference beside the device clip
#      -> $D/deliver4/face-crop-2x-4s.mp4, face-strip.png
#   at both: the torch VAE on the device's own latents above the device's decode -> $D/dec4/face-strip-vae.png
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1029; O=$D/out/4dd5215c522c-dump; X=$D/tf4
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
BOX=610,320,320,240; HEAD=700,385,140,105; FR=10,30,50,70,100
say() { echo "[crop1029] $(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
cd $P/t1029 || exit 10
pair() {  # left clip file, left label, crop mp4, strip png
  [ -s "$1" ] || { say "no clip $1"; return 0; }
  [ -s "$3" ] || { $CPU $PY deliver1029.py crop --a "$1" --dump $O --tag dev4a --crop $BOX --left "$2" --out "$3.part.mp4" && mv "$3.part.mp4" "$3"; }
  [ -s "$4" ] || $CPU $PY deliver1029.py strip --a "$1" --b $O/dev4a.yuv.npy --firsts 0,0 --frames $FR --crop $HEAD --zoom 3 \
    --labels "$2,device" --out "$4"
  say "$(ls -la "$3" "$4" 2>&1 | tr '\n' ' ')"
}
vae() {
  [ -s $D/dec4/dev4a_torch.rgb.npy ] && [ ! -s $D/dec4/face-strip-vae.png ] && $CPU $PY deliver1029.py strip --a $D/dec4/dev4a_torch.rgb.npy \
    --b $O/dev4a.yuv.npy --firsts 0,0 --frames $FR --crop $HEAD --zoom 3 --labels "torch VAE on device latents,device" --out $D/dec4/face-strip-vae.png
}
n=0; until [ -e $X/ready ]; do n=$((n + 1)); [ $n -le 480 ] || { say "no $X/ready after 4 h"; break; }; sleep 30; done
[ -e $X/ready ] && pair $X/ref.rgb.npy "torch forward 4 from device input" $X/deliver/face-crop-2x-4s-fwd4.mp4 $X/deliver/face-strip-fwd4.png
vae; date > $X/crops.ready
n=0; until [ -e $D/parity4.ready ]; do n=$((n + 1)); [ $n -le 960 ] || { say "no $D/parity4.ready after 8 h"; exit 1; }; sleep 30; done
pair $D/ref4/ref.rgb.npy "torch reference (fp32)" $D/deliver4/face-crop-2x-4s.mp4 $D/deliver4/face-strip.png
vae; date > $D/deliver4/crops.ready
say "done"
