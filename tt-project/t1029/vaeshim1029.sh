#!/bin/bash
# t1029: does the device VAE add shimmer? 10 s device clip, frames 119-174: the torch VAE on the device's latents
# against the device's own decode of the same latents, both through one encode (libx264 crf 18, 24 fps), then the
# chat agent's shimmer measure on each. CPU only, through fasth3-cpu (CPUs 16-23, 4 threads, nice 19).
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1029; T=$P/t1029
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu; S=/home/smarton/chat-run/shimmer.py
O=$D/dec10; out=$O/shimmer.jsonl
if [ ! -s $O/vae-device-119-174.mp4 ] || [ ! -s $O/vae-torch-119-174.mp4 ]; then
  $CPU $PY -c "
import sys; sys.path.insert(0, '$T')
from pathlib import Path
import numpy as np
import deliver1029 as d
_, tr = d.load_clip(Path('$O/dev10_torch.rgb.npy'))
_, dr = d.load_clip(Path('$D/out/4dd5215c522c-dump/dev10.yuv.npy'))
dr = dr[119:119 + len(tr)]
assert len(dr) == len(tr) == 56, (len(dr), len(tr))
d.encode(tr, Path('$O/vae-torch-119-174.part.mp4'), 24)
d.encode(dr, Path('$O/vae-device-119-174.part.mp4'), 24)" || exit 11
  mv $O/vae-torch-119-174.part.mp4 $O/vae-torch-119-174.mp4 && mv $O/vae-device-119-174.part.mp4 $O/vae-device-119-174.mp4 || exit 12
fi
for c in $O/vae-torch-119-174.mp4 $O/vae-device-119-174.mp4; do
  grep -qs "\"$(basename $c)\"" $out && continue
  l=$($CPU $PY $S "$c" 2> $out.err | tail -1)
  [ -n "$l" ] || exit 13
  echo "$l" | sed "s|^{|{\"clip\": \"$(basename $c)\", |" >> $out
done
cat $out
