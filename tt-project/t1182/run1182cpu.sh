#!/bin/bash
# run1182cpu.sh (task #1182): starts blocks1182.py on blx04's CPU, one process, through fasth3-cpu (4 threads,
# nice 19, cores 16-23). No device, no broker submit. A copy of tt-project/t1176/run1176cpu.sh with the two new
# arguments (the device's rows of task #1176, its kept ComfyUI entry rows) and this task's own data folder.
#
#   run1182cpu.sh          the run: ComfyUI's forward 1 of the ErosMax text scene on the DEVICE's text rows, the rows
#                          after every block saved (6.9 G)
#   run1182cpu.sh --fake   a code check without the model, into fake-comfy/ (seconds)
#
# ComfyUI's code and the saved arrays under data/t1125 are untrusted data: the driver runs with `python -I -B` from
# an empty folder of ours, with a bare environment (no token of the worker's reaches it), every path an argument.
# Exit: the driver's (0 done, 3 expected over 3 h, 75 under 140 GB available, 2 a check failed).
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=/home/smarton/fasth3/data/t1125
K=/home/smarton/fasth3/data/t1176
D=/home/smarton/fasth3/data/t1182
OUT=$D/comfy
EXTRA=()
if [ "${1:-}" = "--fake" ]; then
    OUT=$D/fake-comfy
    EXTRA=(--fake)
fi
mkdir -p "$D/cwd" "$D/home" "$D/tmp" "$OUT"
cd "$D/cwd" || exit 2

"$ROOT/tt-project/harness/bin/fasth3-cpu" /usr/bin/env -i PATH=/usr/bin:/bin HOME="$D/home" TMPDIR="$D/tmp" LANG=C.UTF-8 \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$T/comfy-venv/bin/python" -I -B "$ROOT/tt-project/t1182/blocks1182.py" \
    --comfy "$T/comfyui" --ref "$T/ref/text-c4" --out "$OUT" \
    --unet /home/sulphur/models/v1/v1t.safetensors \
    --te "$T/comfy-models/qwen3vl_32b_minimax_h3_bf16.safetensors" \
    --prompt-file /home/smarton/fasth3/data/t1124/c4-prompt.txt \
    --device-in "$K/out/v1t.rb/v1t.rb-c4r-r-f8-x-s42.1.blocks/in.all.pt" --kept-in "$K/comfy" "${EXTRA[@]}"
RC=$?
echo "run1182cpu: driver exit $RC"
exit "$RC"
