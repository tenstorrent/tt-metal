#!/bin/bash
# Task 1125: ComfyUI's requirements into a fresh venv of its own (no token in the environment, nothing into our environments).
set -u
D=/home/smarton/fasth3/data/t1125
PIP="env -i HOME=$D/venv-home PATH=/usr/bin:/bin $D/comfy-venv/bin/python -I -m pip --no-cache-dir --disable-pip-version-check"
cd $D/venv-home || exit 2
$PIP install -q --upgrade pip || exit 3
$PIP install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu || exit 4
$PIP install -q -r $D/comfyui/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu || exit 5
$PIP list 2>/dev/null | grep -i -E '^(torch|torchvision|torchaudio|transformers|numpy|safetensors|av|comfy)' 
echo VENV1125 ok
