#!/bin/bash
# [LX_SHIFT=<video shift>] refrun.sh <r1|r3> <out dir name> <cores> <prompt file> [<start frame>|- [<seed>]]
# One CPU reference of task 1124 (ref1124.py) on the given cores, nice 19, 4 torch threads, no token in the
# environment, python -I from the output folder (none of the downloaded trees). Start it with ttp detach.
set -u
WHICH=$1; NAME=$2; CORES=$3; PROMPT=$4; IMAGE=${5:--}; SEED=${6:-42}
D=/home/smarton/fasth3/data/t1124; A=/home/smarton/models/lightx2v-h3-turbo
case $WHICH in
  r1) W=$A/minimax_h3_hyperflow_8step_v1.0.safetensors ;;
  r3) W=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors ;;
  *) echo "refrun: r1 or r3" >&2; exit 2 ;;
esac
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p "$D/$NAME" && cd "$D/$NAME" || exit 2
extra=()
[ "$IMAGE" = - ] || extra=(--image "$IMAGE")
[ -z "${LX_SHIFT:-}" ] || extra+=(--lx-shift "$LX_SHIFT")  # r3 only: the video shift (ref1124.py default 6)
exec nice -n 19 taskset -c "$CORES" $D/venv-ref/bin/python -I /home/smarton/fasth3/tt-metal/tt-project/t1124/ref1124.py \
  "$WHICH" --out "$D/$NAME" --prompt-file "$PROMPT" --hyperflow-src $D/src-gh-hyperflow/repo/src --weights "$W" \
  --num-frames 124 --seed "$SEED" --threads 4 "${extra[@]}"
