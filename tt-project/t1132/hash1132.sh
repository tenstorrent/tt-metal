#!/bin/bash
# Task #1132: sha256 of every file HyperFlow, LightX2V and base H3 load on blx04 (read only).
# Usage: hash1132.sh <out file>   One file at a time, small ones first; a rerun skips files already in <out>.
set -u
OUT=$1
touch "$OUT"
list() {
  echo /home/sulphur/models/hyperflow/minimax_h3_hyperflow_8step_v1.0.safetensors
  find -L /home/smarton/models/lightx2v-h3-turbo -maxdepth 1 -type f | sort
  find -L /home/smarton/models/minimax-h3 -maxdepth 2 -type f -not -path '*/.git/*' -size -100M | sort
  for d in audio_vae vae transformer transformer_ref text_encoder; do
    find -L /home/smarton/models/minimax-h3/$d -maxdepth 1 -type f -size +100M | sort
  done
}
list | while read -r f; do
  grep -qF "  $f" "$OUT" && continue
  s=$(stat -L -c %s "$f")
  h=$(ionice -c3 sha256sum "$f" | cut -d' ' -f1)
  echo "$h  $s  $f" >> "$OUT"
done
echo DONE >> "$OUT"
