#!/bin/bash
# Task 1224: task 1136's stage_e.py (read only, unchanged) on task 1194's two device twins of the ltx-rt head
# (blx04 jobs 349 HyperFlow 8 and 350 LightX2V 4, tree b6a77fd244e6, float32 encoder, ex4 at 1344x768, seed 44):
# device encode against the authors' CPU encode, the model's frame-0 latent against the encoded picture, and the
# authors' VAE decode (fp32, CPU) of two whole tiles with latent 0 as the model left it, as the device encoded the
# picture and as the authors' VAE encodes it. CPU only, one process at a time through fasth3-cpu.
set -u
R=/home/smarton/fasth3/tt-metal/tt-project
cd /tmp
for d in hf:hf-ex4s-n39-f8-a-s44 lx:lx-ex4s-n39-f4-a-s44; do
  "$R/harness/bin/fasth3-cpu" /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B "$R/t1136/stage_e.py" \
    /home/smarton/fasth3/data/t1224/stage-e "/home/smarton/fasth3/data/t1194/out/${d%%:*}" "${d##*:}" || exit 1
done
