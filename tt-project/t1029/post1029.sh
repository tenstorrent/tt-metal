#!/bin/bash
# t1029: what follows the device dump job, with no model run. Waits for the chain's done marker, then on the CPU
# (8 threads, beside the running reference):
#   1. inputs and forwards (noise, embeddings, sigmas, the device's two 4 s clips, the forwards the reference has)
#      -> $O/early.json
#   2. step 1b: the device's final 10 s latents through the official torch VAE, latent frames 35-51 only (3 of the
#      VAE's 14 chunks: clip frames 119-174; the VAE decodes each 7-latent-frame chunk on its own, so frames 124-174
#      are what the full decode gives) -> $D/dec10/dev10_torch.rgb.npy (56 frames, frame 0 = clip frame 119);
#      per-frame PSNR of that against the device's own frames before export, and of the mp4 against those frames;
#      the face crop of frames 140-160, torch decode over device decode -> $D/dec10/strip_140_160.png
#   3. waits (30 min at most) for the reference's forward 1, early.json again, then $D/dec10/split1b.ready
#   4. the full torch decode of the device's 4 s latents -> $D/dec4/dev4a_torch.rgb.npy, PSNR against the device's frames
#   5. follows the reference: early.json again after each of its forwards 2-4; once its frames exist
#      ($D/ref4/ref.rgb.npy), the clips and the per-frame PSNR in the staging folder $D/deliver4, then $D/parity4.ready
# Every step skips what exists, so a rerun continues. Each finished unit is reported with `ttp progress report`.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1029; T=$P/t1029
O=$D/out/4dd5215c522c-dump; PR=$D/src/diffusers-pr14355; TREE=$D/tree-4dd5215c522c
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
C="--pr $PR --tree $TREE"; CROP=720,390,150,130
say() { echo "[post1029] $(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
early() { nice -n 10 python cmp1029.py early --dump $O --ref4 $D/ref4 --embeds $D/embeds_torch.pt --out $O/early.json > /dev/null; }
report() { ttp progress report result --key "t1029-$1" "$2" > /dev/null 2>&1 || true; }
REFRC=$P/state/runs/3732/ref1029.rc
waitfile() {  # file, tries of 30 s -> 1 when it is not there (time out, or the reference chain ended without it)
  local n=0
  until [ -s "$1" ]; do
    n=$((n + 1)); [ $n -le $2 ] || return 1
    if [ -e $REFRC ]; then sleep 5; [ -s "$1" ] && break; return 1; fi
    sleep 30
  done
  sleep 20
}
n=0; until [ -e $T/chain1029dump.done ]; do n=$((n + 1)); [ $n -le 1440 ] || { say "no done marker after 12 h"; exit 21; }; sleep 30; done
say "chain ended $(cat $T/chain1029dump.done): $(tail -1 $T/chain1029dump.results 2>/dev/null)"
[ -s $O/dev10.pt ] || [ -s $O/dev4a.pt ] || { say "no dump in $O"; exit 20; }
mkdir -p $D/dec10 $D/dec4; cd $T || exit 10
early && say "early.json written" || say "early failed"
report inputs "device dump of blx04 job read ($(ls $O/*.pt 2>/dev/null | wc -l) clips with latents); inputs compared in $O/early.json"
decode() {  # tag, frames to decode, folder, clip frame number of the first decoded frame, latent window or -, PSNR range
  local tag=$1 frames=$2 dir=$3 first=$4 win=$5 lo=$6 hi=$7
  [ -s $O/$tag.pt ] || { say "$tag: no dump"; return 0; }
  [ "$win" = - ] && win= || win="--window $win"
  [ -s $dir/${tag}_final.pt ] || python cmp1029.py rows --dump $O --tag $tag $win --out $dir/${tag}_final.pt || return 1
  [ -s $dir/${tag}_torch.rgb.npy ] || nice -n 10 python -u ref1029.py decode $C --rows-file $dir/${tag}_final.pt --frames $frames \
    --threads 8 --no-audio --out $dir --name ${tag}_torch || return 1
  nice -n 10 python cmp1029.py frames --a $dir/${tag}_torch.rgb.npy --a-first $first --b $O/$tag.yuv.npy \
    --csv $dir/psnr_torchdecode_vs_device.csv --from $lo --to $hi > $dir/frames_torch_vs_device.json || return 1
  nice -n 10 python cmp1029.py frames --a $O/$tag.mp4 --b $O/$tag.yuv.npy --csv $dir/psnr_mp4_vs_preexport.csv \
    --from $lo --to $hi > $dir/frames_mp4_vs_pre.json || return 1
  ffprobe -v error -show_entries stream=codec_name,profile,pix_fmt,width,height,r_frame_rate,bit_rate,nb_frames,color_space,color_range,sample_rate,channels \
    -of compact $O/$tag.mp4 > $dir/ffprobe.txt 2>&1
  say "$tag: $(cat $dir/frames_torch_vs_device.json)"; say "$tag: $(cat $dir/frames_mp4_vs_pre.json)"
}
decode dev10 56 $D/dec10 119 35,52 140 161 || { say "dev10 decode failed"; FAIL=1; }
[ -s $D/dec10/dev10_torch.rgb.npy ] && nice -n 10 python deliver1029.py strip --a $D/dec10/dev10_torch.rgb.npy --b $O/dev10.yuv.npy \
  --firsts 119,0 --frames 140,145,150,152,155,160 --crop $CROP --labels "torch VAE on device latents,device decode" \
  --out $D/dec10/strip_140_160.png
[ -s $D/dec10/frames_torch_vs_device.json ] && report split1b "torch VAE on the device's 10 s latents, frames 119-174: $(cut -c1-400 $D/dec10/frames_torch_vs_device.json)"
waitfile $D/ref4/fwd1.pt 60 || say "no reference forward 1 yet"
early; say "split 1b ready"; date > $D/dec10/split1b.ready
decode dev4a 107 $D/dec4 0 - 0 107 || { say "dev4a decode failed"; FAIL=1; }
[ -s $D/dec4/frames_torch_vs_device.json ] && report dec4 "torch VAE on the device's 4 s latents: $(cut -c1-400 $D/dec4/frames_torch_vs_device.json)"
early
for i in 1 2 3 4; do
  waitfile $D/ref4/fwd$i.pt 360 || { say "reference forward $i missing"; FAIL=1; break; }
  early; say "reference forward $i in early.json"; report ref-fwd$i "torch reference forward $i of 4 done; device against reference per forward in $O/early.json"
done
if waitfile $D/ref4/ref.rgb.npy 240; then
  nice -n 10 python deliver1029.py clips --ref $D/ref4 --dump $O --tag dev4a --out $D/deliver4 --main > $D/deliver4.json 2> $D/deliver4.err \
    && report ref4 "torch reference clip (4 s) decoded; device against it per frame: $(cut -c1-300 $D/deliver4.json)" \
    || { say "clips failed: $(tail -2 $D/deliver4.err)"; FAIL=1; }
else
  say "no reference frames"; FAIL=1
fi
echo "$(date) fail=${FAIL:-0}" > $D/parity4.ready
say "done"; exit ${FAIL:-0}
