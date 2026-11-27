#!/bin/bash
# t832: stages the base MiniMax H3 transformer (14 shards, 64.9 GB, and its index) on exabox, where only its
# config.json was staged: standard H3, HyperFlow and LightX2V all load it (the LoRA models merge onto it).
# Runs on the exabox login node: a plain download of each file from the public repo MiniMaxAI/MiniMax-H3
# (not gated; no token), 3 at a time, each kept only if its sha256 equals the repo's LFS hash (read 08:25 PST
# 11-27; the same at main and at 83db0c0efe6e, the revision HyperFlow names as its base; blx04's copy has the
# same sizes, and its index and config files are the repo's). A kept file gets <name>.ok with its sha256, as
# the files staged before it have. A rerun skips a file that has its .ok.
# Log: $F/t832/stage-base.log, last line STAGE_RC=<rc>.
D=/data/smarton/fasth3/models/minimax-h3/transformer; cd $D || exit 2
U=https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/main/transformer
get() {  # <sha256> <name>
  if [ -e $2 ] && [ "$(cat $2.ok 2>/dev/null)" = "$1" ]; then echo "have $2"; return 0; fi
  curl -sSL --fail --retry 3 -C - -o $2.part "$U/$2" || { echo "download failed: $2"; return 1; }
  echo "$1  $2.part" | sha256sum -c --status || { echo "sha256 mismatch: $2 ($(stat -c %s $2.part) bytes)"; rm -f $2.part; return 1; }
  mv $2.part $2 && echo $1 > $2.ok; echo "ok $2 $(stat -c %s $2) bytes $(date -u +%T)"
}
date -u '+%F %T UTC start'
pids=""; n=0; rc=0
while read -r sha name; do
  get $sha $name & pids="$pids $!"; n=$((n + 1))
  if [ $n -ge 3 ]; then for p in $pids; do wait $p || rc=1; done; pids=""; n=0; fi
done <<'LIST'
2d847200c45c09dd7f973c1b096663068408ef851ee0b3711d059b6dc5dcd028 diffusion_pytorch_model-00001-of-00014.safetensors
2c4d362eddd2802180ac9c744849eb9ba8d9c8b984bdf9822cb02ed004b29184 diffusion_pytorch_model-00002-of-00014.safetensors
949c5aafbbfa5654da730a6a7fafd75adb164d0857b095a30e8bb6d390887d69 diffusion_pytorch_model-00003-of-00014.safetensors
eef7616790105ee839766bb2027203bf2c0d87c6aa038dca84145a8675f5ce28 diffusion_pytorch_model-00004-of-00014.safetensors
43fdf42d638e8bc6745f713fae80c93bb301807a1a5ae7249344ce28e202a494 diffusion_pytorch_model-00005-of-00014.safetensors
6442510b34d173653f0cce5c964b935395a8f7accf0b9cc0aa31aec59805239d diffusion_pytorch_model-00006-of-00014.safetensors
29f48f535c91dac76496ca821eeb16ca24bc4caf3f0cae8b920a89b1f966da6d diffusion_pytorch_model-00007-of-00014.safetensors
c711b096c764bd60f0b8b6ad49518bfab6d614fb788c725add8741c0674a4cd8 diffusion_pytorch_model-00008-of-00014.safetensors
44428defe3976cbb87635ad200b958199e739986697cd29fdf27aeb7294b5944 diffusion_pytorch_model-00009-of-00014.safetensors
3d44939c374c9da382e9c6877e1946adf7b84e08c7a881c068f228d6849411c9 diffusion_pytorch_model-00010-of-00014.safetensors
224d24430b58127a5577721084e0e704a0e74ec96dd7c35bc6fc0994ebd87c33 diffusion_pytorch_model-00011-of-00014.safetensors
48fa2bd8fe134eef565ab2464f1c2589a6657cba0d14283dfc06b532f8961f3c diffusion_pytorch_model-00012-of-00014.safetensors
be5b4b1809f9d546ffd4b3fcf41e5c1e02b819125caa6bc105c109b04c051bd3 diffusion_pytorch_model-00013-of-00014.safetensors
8fbd5e6c1fb1df7ce988ca90f3d59e7610e465c7517e4b344eda4a214ba4b97d diffusion_pytorch_model-00014-of-00014.safetensors
ac30a3b58963f2e735d493475fbb81853a5735ec947619648b3e045acda6783e diffusion_pytorch_model.safetensors.index.json
LIST
for p in $pids; do wait $p || rc=1; done
date -u '+%F %T UTC end'
echo "STAGE_RC=$rc"
