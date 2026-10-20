#!/bin/bash
# t554: non-device staging on blx04 for the ported t503/t511 jobs (idempotent). Needs the t554 builds and weights.
set -eo pipefail
D=/home/smarton/fasth3/data; T=$(cd "$(dirname "$0")" && pwd); VAE=$D/ltx25/vae/ltx-2.5-video-vae-conv-bf16.safetensors
mkdir -p $D/t503/{plug,cache,jit,tmp} $D/t511/{vae,jit,tmp}
cp $T/plug498.py $D/t503/plug/plug498.py
[ -s "$VAE" ] || { echo "MISSING conv VAE $VAE (HF Lightricks/LTX-2.5 vae/ltx-2.5-video-vae-conv-bf16.safetensors, gated; sha256 685b06ee...)"; exit 3; }
[ "$(sha256sum "$VAE" | cut -c1-8)" = 685b06ee ] || { echo "conv VAE sha256 mismatch"; exit 4; }
P=$D/t511/vae/ltx-2.5-video-vae-conv-bf16-vaeprefix.safetensors
[ -s $P ] || { source /home/smarton/fasth3/tt-metal/python_env/bin/activate; python -I $T/makevaeprefix.py "$VAE" $P; }
for W in /home/smarton/fasth3/t503/tt-metal /home/smarton/fasth3/t511/tt-metal; do [ -r $W/ttnn/ttnn/_ttnn.so ] || { echo "no build in $W"; exit 3; }; done
echo "STAGE554 OK"
