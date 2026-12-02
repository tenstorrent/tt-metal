#!/bin/bash
# t1112, the strength ladder (coordinator update 18:47 PST 12-01): the CPU fuse proofs of the LoRA author's MLP-only file
# at 0.5 (label c050) and 1.0 (label c100), then the device driver's own fuse on the picks against each proof.
# Same scripts and arithmetic as fuseproof1112.sh (0.25); reads the two model files read only, as tensors, python -I;
# writes only data/t1112/<label>/fuse-proof.json. One process at a time, through fasth3-cpu.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t1112; R=/home/smarton/fasth3/data/t1112
TURBO=/home/sulphur/models/v1/v1t.safetensors
LORA=/home/sulphur/models/mystic-h3/MysticXXX_MMH3-V5-ref2va.safetensors
export TTP_TASK_ID=${TTP_TASK_ID:-1112}
mkdir -p $R/tmp; cd $R/tmp
for a in "c050 0.5" "c100 1.0"; do
  set -- $a; L=$1; S=$2
  mkdir -p $R/$L
  if [ ! -s $R/$L/fuse-proof.json ]; then
    $G/tt-project/harness/bin/fasth3-cpu $G/python_env/bin/python -I $D/fuseproof1112.py "$TURBO" "$LORA" $S $R/$L/fuse-proof.json.new
    mv $R/$L/fuse-proof.json.new $R/$L/fuse-proof.json
  fi
  $G/tt-project/harness/bin/fasth3-cpu $G/python_env/bin/python -I $D/dry1112_cand.py $D/drive_t1112_cand.py "$TURBO" "$LORA" $S $R/$L/fuse-proof.json
  echo "LADDER_PROOF ok $L $S $(TZ=America/Los_Angeles date '+%H:%M PST')"
done
echo "LADDER_PROOF all ok"
