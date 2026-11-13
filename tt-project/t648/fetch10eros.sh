#!/bin/bash
# #648: fetch the public 10Eros-Max H3 checkpoint sulphur serves (TenStrip/10Eros-Max) and check its sha256.
set -eo pipefail
O=/home/smarton/models/10eros-max; F=10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
SHA=8a670bf9962e7379946f10bede480d3e603d0d1ed2ab02c22d36398f4c796a29
mkdir -p $O
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
cd $O
ionice -c3 python3 -I -c "
from huggingface_hub import hf_hub_download
print(hf_hub_download('TenStrip/10Eros-Max', '$F', local_dir='$O'))"
got=$(sha256sum $O/$F | cut -d' ' -f1)
[ "$got" = "$SHA" ] || { echo "sha256 mismatch: $got"; exit 3; }
echo "$SHA  $F" > $O/$F.sha256ok
echo "fetch ok"
