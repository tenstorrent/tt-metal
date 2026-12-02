#!/bin/bash
# adaln1123.sh   (CPU only, reads only): adaln1123.py on the two ErosMax files, before hybrid1123.sh builds them.
# Writes $R/check/adaln1123.json; one ADALN1123 line per file on stdout.
R=/home/smarton/fasth3/data/t1123; P=/home/smarton/fasth3/tt-metal/tt-project
mkdir -p $R/check $R/tmp
cd $R/tmp || exit 2
exec $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $P/t1123/adaln1123.py \
  /home/smarton/models/minimax-h3 $R/tree-b6a097564b9a/models/tt_dit/models/transformers/minimax_h3/convert_comfy_minimax_h3.py \
  /home/smarton/models/sulphur-3/s3.safetensors $R/check/adaln1123.json \
  /home/sulphur/models/v1/v1n.safetensors /home/sulphur/models/v1/v1nm025.safetensors
