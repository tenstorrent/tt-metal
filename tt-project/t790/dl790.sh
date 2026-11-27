#!/bin/bash
# t790: fetch the two FastH3 Preview v1 4-step adapters (public, MiniMax H3 Community License) and check sha256
# against the repo's adapter_manifest.json. Writes <file>.sha256ok on a match.
set -o pipefail
D=/home/smarton/models/fasth3-preview-v1-lora
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { echo "[t790] /home at ${use}%"; exit 5; }
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY' || exit 4
from huggingface_hub import hf_hub_download
for f in ("adapter_manifest.json", "dense-datafree/adapter_model.safetensors", "vsa-datafree/adapter_model.safetensors"):
    print(hf_hub_download("FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA", f, revision="f509e629374cac104e7f62daecce6d1488a3041d",
                          local_dir="/home/smarton/models/fasth3-preview-v1-lora"), flush=True)
PY
rc=0
chk() { got=$(sha256sum "$D/$1" | cut -d' ' -f1); if [ "$got" = "$2" ]; then echo "$2" > "$D/$1.sha256ok"; echo "[t790] ok $1"; else echo "[t790] sha mismatch $1: $got"; rc=6; fi; }
chk dense-datafree/adapter_model.safetensors 4ce198c83132251b7fd0de2503823aa49c53983f068318f66cb19eaefb7fcc12
chk vsa-datafree/adapter_model.safetensors 42dc502a2078f166c396a1fa75f29728d1844363652d345d5ef3e2b444ed6470
exit $rc
