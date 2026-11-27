#!/bin/bash
# t832: stages the two public LoRA files of the LightX2V and HyperFlow H3 models on exabox, where
# h3-832.sh reads them ($F/models/lightx2v-h3-turbo, the folder name blx04 uses). Runs on the exabox login
# node (it reaches huggingface.co; the tunnel from blx04 carries about 2 MB/s): a plain download of each file
# from its public repo, kept only if its sha256 equals blx04's copy (and the repo's own LFS hash, read
# 08:19 PST 11-27). No token. A rerun skips a file already there with the right hash.
# Start (one call over the shared connection): see NOTES.md. Log: $F/t832/stage-lora.log, last line STAGE_RC=<rc>.
D=/data/smarton/fasth3/models/lightx2v-h3-turbo; mkdir -p $D; cd $D || exit 2
get() {  # <url> <sha256> <name>
  if [ -e $3 ] && echo "$2  $3" | sha256sum -c --status; then echo "have $3"; return 0; fi
  curl -sSL --fail --retry 3 -C - -o $3.part "$1" || { echo "download failed: $3"; return 1; }
  echo "$2  $3.part" | sha256sum -c --status || { echo "sha256 mismatch: $3 ($(stat -c %s $3.part) bytes)"; rm -f $3.part; return 1; }
  mv $3.part $3; echo "ok $3 $(stat -c %s $3) bytes"
}
rc=0
date -u '+%F %T UTC start'
get https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
  97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors || rc=1
get https://huggingface.co/VideoRebirthAI/hyperflow/resolve/main/minimax_h3_hyperflow_8step_v1.0.safetensors \
  9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447 minimax_h3_hyperflow_8step_v1.0.safetensors || rc=1
date -u '+%F %T UTC end'
echo "STAGE_RC=$rc"
