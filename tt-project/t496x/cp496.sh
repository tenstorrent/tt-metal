#!/bin/bash
# t496 host step before the device job (no device): copy the LTX-2.3 weights from the shared model store (NFS) to
# the node's local disk, so the device process reads nothing from a network fs. Blobs are the same files the
# g15blx02 runs used (sha256 = blob name). usage: cp496.sh <node-local dir>
set -eo pipefail
L=${1:?node-local dir}; S=/mnt/models/huggingface/hub
LTX=models--Lightricks--LTX-2.3; REV=5948be4ced3a4493d1f836df64378ff136ddb770
G=models--google--gemma-3-12b-it-qat-q4_0-unquantized/snapshots/68f7ee4fbd59087436ada77ed2d62f373fdd4482
mkdir -p $L/w $L/hf/hub/$LTX/refs $L/hf/hub/$LTX/snapshots/$REV
cp -L $S/$LTX/snapshots/$REV/ltx-2.3-22b-distilled-1.1.safetensors $L/w/
cp -L $S/$LTX/snapshots/$REV/ltx-2.3-spatial-upscaler-x2-1.1.safetensors $L/hf/hub/$LTX/snapshots/$REV/
printf %s $REV > $L/hf/hub/$LTX/refs/main
cp -rL $S/$G $L/w/gemma
[ "$(stat -c %s $L/w/ltx-2.3-22b-distilled-1.1.safetensors)" = "$(stat -Lc %s $S/$LTX/blobs/b33b7fe4bbfe084f484be4aaf90b0f1d95dca20d403ac4c0e037eb8c4f0af7cc)" ]
du -sh $L/w $L/hf
