#!/bin/bash
# t1112: the fix candidate's CPU fuse proof (fuseproof1112.py) through fasth3-cpu; reads the served Turbo file and the
# LoRA author's MLP-only file (read only, as tensors, python -I), writes only data/t1112/cand/fuse-proof.json.
# With `dry`: the device driver's own fuse function on the picks, against that proof (dry1112_cand.py).
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t1112; R=/home/smarton/fasth3/data/t1112
TURBO=/home/sulphur/models/v1/v1t.safetensors
LORA=/home/sulphur/models/mystic-h3/MysticXXX_MMH3-V5-ref2va.safetensors
mkdir -p $R/cand
if [ "${1:-}" = repick ]; then  # the picks again from the record, no fuse
  exec $G/tt-project/harness/bin/fasth3-cpu $G/python_env/bin/python -I $D/fuseproof1112.py --repick $R/cand/fuse-proof.json
fi
if [ "${1:-}" = dry ]; then
  exec $G/tt-project/harness/bin/fasth3-cpu $G/python_env/bin/python -I $D/dry1112_cand.py $D/drive_t1112_cand.py "$TURBO" "$LORA" 0.25 $R/cand/fuse-proof.json
fi
exec $G/tt-project/harness/bin/fasth3-cpu $G/python_env/bin/python -I $D/fuseproof1112.py "$TURBO" "$LORA" 0.25 $R/cand/fuse-proof.json
