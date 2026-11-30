#!/bin/bash
# t1029: the torch fp32 reference on the CPU, start to end (ref1029.py says what the reference is). Detached; every
# step resumes from its files, so a rerun after a reboot continues.
#   1. prompt embeddings of seed 6's prompt from the fp32 Qwen3-VL conditioner        -> embeds_torch.pt
#   2. 4 forwards (the device's schedule: 5 sigmas at shift 12/3), 4 s (107 frames), noise of seed 6  -> ref4/
#   3. plain VAE decode of the result                                                  -> ref4/ref.rgb.npy, ref.audio.npy
#   4. the same at 8 forwards (forward 1 is shared with the 4-forward run)             -> ref8/
# Threads: 16, on the cores the daemon's affinity gives (16-31, 48-63).
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1029
PR=$D/src/diffusers-pr14355; TREE=$D/tree-4dd5215c522c; CKPT=/home/sulphur/models/v1/v1t.safetensors
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
R="python -u $P/t1029/ref1029.py"; C="--pr $PR --tree $TREE"
mkdir -p $D/ref4 $D/ref8 $D/tmp; cd $D || exit 10
[ -s embeds_torch.pt ] || $R encode $C --prompt-json $P/t1022/cases.json --seed 6 --out $D/embeds_torch.pt || exit 11
[ -s ref4/fwd4.pt ] || $R run $C --ckpt $CKPT --embeds $D/embeds_torch.pt --seed 6 --frames 107 --out $D/ref4 || exit 12
[ -s ref4/ref.rgb.npy ] || $R decode $C --rows-file $D/ref4/fwd4.pt --frames 107 --out $D/ref4 || exit 13
echo "[refchain] 4-forward reference decoded $(date -u '+%F %T') UTC"
[ -s ref8/fwd8.pt ] || $R run $C --ckpt $CKPT --embeds $D/embeds_torch.pt --seed 6 --frames 107 --steps 9 \
  --first-from $D/ref4 --out $D/ref8 || exit 14
[ -s ref8/ref.rgb.npy ] || $R decode $C --rows-file $D/ref8/fwd8.pt --frames 107 --out $D/ref8 || exit 15
echo "[refchain] 8-forward reference decoded $(date -u '+%F %T') UTC"
