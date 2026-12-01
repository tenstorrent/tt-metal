#!/bin/bash
# t1094 fp32 PyTorch reference of the two-pass recipe on the CPU: hedgehog (case 4, wording s4), seed 42, text job,
# 4 s (107 frames), Mystic 0.25 file as fp32. Started by cpu1094.sh (inside its fasth3-cpu tree: 4 threads).
#   encode (fp32 Qwen3-VL) -> first pass 736x416, 8 lcm forwards -> learned upscaler -> second pass 1344x768,
#   3 lcm forwards on the tail from 0.813 noise -> plain fp32 VAE decode -> the export (x264 veryfast crf 17).
# Every step resumes from its files (a forward resumes at its block). Why text and 4 s: ref1094.py's header.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1094; D=$P/t1094; X=$R/ref
PR=/home/smarton/fasth3/data/t1029/src/diffusers-pr14355; TREE=$R/tree-ad0eadcc6592
CKPT=/home/sulphur/models/v1/v1tm025.safetensors
UPW=/home/smarton/fasth3/data/t1037/dl-weights/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
C="--pr $PR --tree $TREE"; N=107; TH=4; SEED=42
mkdir -p $X $R/tmp; cd $X || exit 10
[ -s start.epoch ] || date +%s > start.epoch
step() { echo "[ref1094] $* $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST')"; }
[ -s prompt.txt ] || python -c "import json,sys; sys.stdout.write(json.load(open('$D/cases.json'))['4']['video_prompt'])" > prompt.txt || exit 10
[ -s embeds.pt ] || python -u $P/t1029/ref1029.py encode $C --prompt-file $X/prompt.txt --seed $SEED --threads $TH --out $X/embeds.pt >> encode.log 2>&1 || exit 11
step "prompt encoded"
[ -s p1/final.pt ] || python -u $D/ref1094.py run $C --ckpt $CKPT --embeds $X/embeds.pt --seed $SEED --frames $N --height 416 --width 736 \
  --threads $TH --pool $TH --out $X/p1 >> p1.log 2>&1 || exit 12
step "first pass done"
[ -s p1.safetensors ] || python -u $D/ref1094.py latent $C --rows-file $X/p1/final.pt --frames $N --height 416 --width 736 --out $X/p1.safetensors >> p1.log 2>&1 || exit 13
[ -s up.safetensors ] || { python $D/upscale1094.py --weights $UPW --in $X/p1.safetensors --out $X/up.part.safetensors --width 1344 --height 768 \
  --threads $TH --log $X/upscale.jsonl >> upscale.log 2>&1 && mv up.part.safetensors up.safetensors; } || exit 14
step "upscaled"
[ -s p2/final.pt ] || python -u $D/ref1094.py run $C --ckpt $CKPT --embeds $X/embeds.pt --seed $SEED --frames $N --height 768 --width 1344 \
  --threads $TH --pool $TH --start $X/up.safetensors --audio-from $X/p1/final.pt --out $X/p2 >> p2.log 2>&1 || exit 15
step "second pass done"
[ -s ref.rgb.npy ] || python -u $P/t1029/ref1029.py decode $C --rows-file $X/p2/final.pt --frames $N --threads $TH --name ref --out $X >> decode.log 2>&1 || exit 16
step "decoded"
[ -s ref-2p-030-t-c4-s42-4s.mp4 ] || python $D/ref1094.py mp4 $C --rgb $X/ref.rgb.npy --out $X/ref-2p-030-t-c4-s42-4s.mp4 >> decode.log 2>&1 || exit 17
date +%s > end.epoch
echo "$(( ($(cat end.epoch) - $(cat start.epoch)) / 60 )) min wall from start to export, pauses included" > took.txt
touch done
step "reference clip exported: $(cat took.txt)"
