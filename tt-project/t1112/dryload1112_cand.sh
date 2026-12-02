#!/bin/bash
# t1112: the candidate driver's whole pick path on the host CPU, no device (dryload1112_cand.py): the job's tree copy,
# build and settings, the full read of the Turbo file and the fuse of the author's MLP-only file at 0.25, checked
# against fuse-proof.json. Reads only; the scratch folder is removed at the end; the summary is cand/dryload.json.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=$P/t1112; R=/home/smarton/fasth3/data/t1112
B=$P/worktrees/t889; W=$R/tree-2c54fa19e0ee
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p $T/home $T/jit
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/jit HOME=$T/home \
  MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 H3_TRANSFORMER_LAYOUT=comfy_pruned H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0
export T1112_ROOT=$T T1112_DEADLINE=0 T1112_JOB=dry T1112_ARM=cand T1112_FRAME=$R/in/ex4-first.png T1112_CASES=$R/in/cases.json \
  T1112_TURBO=/home/sulphur/models/v1/v1t.safetensors T1112_MYSTIC=/home/sulphur/models/v1/v1tm025.safetensors \
  T1112_LORA=/home/sulphur/models/mystic-h3/MysticXXX_MMH3-V5-ref2va.safetensors T1112_LORA_STRENGTH=0.25 \
  T1112_FUSE_PROOF=$R/cand/fuse-proof.json H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors
$P/harness/bin/fasth3-cpu $G/python_env/bin/python -I $D/dryload1112_cand.py $D/drive_t1112_cand.py $W $B/ttnn $B/tools \
  /home/smarton/fasth3/private/fine-noise/repaint-layers/keyset.json $R/cand/dryload.json
