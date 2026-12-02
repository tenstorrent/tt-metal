#!/bin/bash
# run1170.sh (task #1170): starts rope1170.py on blx04's CPU, one process, through fasth3-cpu (4 threads, nice 19,
# cores 16-23), and passes each finished forward's line on as a `ttp note`. No device, no broker submit.
#
#   run1170.sh          the run: control forward, then forwards 1-4 under our RoPE frequencies
#   run1170.sh --fake   a code check without the model, into fake-out/ (seconds)
#
# ComfyUI's code and the saved arrays under data/t1125 are untrusted data: the driver runs with `python -I -B` from
# an empty folder of ours, with a bare environment (no token of the worker's reaches it), every path an argument.
# Exit: the driver's (0 done, 3 too slow by the control forward, 75 under 140 GB available, 2 a check failed).
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=/home/smarton/fasth3/data/t1125
D=/home/smarton/fasth3/data/t1170
OUT=$D/out
EXTRA=()
if [ "${1:-}" = "--fake" ]; then
    OUT=$D/fake-out
    EXTRA=(--fake)
fi
mkdir -p "$D/cwd" "$D/home" "$D/tmp" "$OUT"
cd "$D/cwd" || exit 2

"$ROOT/tt-project/harness/bin/fasth3-cpu" /usr/bin/env -i PATH=/usr/bin:/bin HOME="$D/home" TMPDIR="$D/tmp" LANG=C.UTF-8 \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$T/comfy-venv/bin/python" -I -B "$ROOT/tt-project/t1170/rope1170.py" \
    --comfy "$T/comfyui" --ref "$T/ref/text-c4" --out "$OUT" \
    --unet /home/sulphur/models/v1/v1t.safetensors \
    --te "$T/comfy-models/qwen3vl_32b_minimax_h3_bf16.safetensors" \
    --prompt-file /home/smarton/fasth3/data/t1124/c4-prompt.txt "${EXTRA[@]}" &
PID=$!

# Each line the driver adds to notes.txt (one per finished forward) goes out once as a note.
sent=0
post() {
    [ -f "$OUT/notes.txt" ] || return 0
    [ "${#EXTRA[@]}" -eq 0 ] || return 0
    total=$(wc -l < "$OUT/notes.txt")
    while [ "$sent" -lt "$total" ]; do
        sent=$((sent + 1))
        line=$(sed -n "${sent}p" "$OUT/notes.txt")
        (cd "$ROOT" && ttp note "t1170 (CPU, ErosMax text scene): $line") > /dev/null 2>&1 || true
    done
}
while [ -d "/proc/$PID" ]; do
    sleep 30
    post
done
wait "$PID"
RC=$?
post
echo "run1170: driver exit $RC"
exit "$RC"
