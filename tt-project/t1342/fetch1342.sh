#!/bin/bash
# Task 1342: ComfyUI's own H3 text encoder and VAE files (Comfy-Org/MiniMax-H3 at 4b53a35, public, no token), for the
# card clip on CPU. Untrusted data: its own new directory, safetensors only, sizes and sha256 checked against the
# hub's own file table.
set -u
D=/home/smarton/fasth3/data/t1342/comfy-models
REV=4b53a35191437de05370da548e59aeabe2a5a09a
B=https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/$REV
A=https://huggingface.co/api/models/Comfy-Org/MiniMax-H3/tree/$REV
mkdir -p $D && cd $D || exit 2
rc=0
C="env -i PATH=/usr/bin:/bin HOME=$D curl -s -S -L --retry 5 --retry-delay 5"
$C -o tree-vae.json $A/vae || rc=1
$C -o tree-te.json $A/text_encoders || rc=1
for f in vae/minimax_h3_audio_vae_fp32.safetensors vae/minimax_h3_video_vae_fp16.safetensors text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors; do
  o=$(basename $f)
  [ -s $o ] && continue
  $C -C - -o $o.part $B/$f && mv $o.part $o || rc=1
done
[ $rc = 0 ] || exit $rc
sha256sum *.safetensors > SHA256SUMS
python3 -I - <<'PY' || exit 3
import json
want = {}
for t in ("tree-vae.json", "tree-te.json"):
    for e in json.load(open(t)):
        if "lfs" in e:
            want[e["path"].split("/")[-1]] = (e["lfs"]["oid"], e["lfs"]["size"])
bad = 0
for line in open("SHA256SUMS"):
    digest, name = line.split()
    ok = want.get(name, ("", 0))[0] == digest
    print("CHECK", name, digest[:16], "hub", want.get(name, ("?", 0))[0][:16], "ok" if ok else "MISMATCH")
    bad += not ok
raise SystemExit(bad)
PY
echo FETCH1342 ok
