#!/bin/bash
# sha256 and size of every weight file the arms of task 1442 use (CPU only, read only on the sources).
set -u
A=/home/smarton/models/lightx2v-h3-turbo
O=/home/smarton/fasth3/private/eros-adapters/FILES.txt
T=$O.tmp.$$
: > "$T"
for f in /home/sulphur/models/v1/v1n.safetensors /home/sulphur/models/v1/v1t.safetensors \
         $A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors $A/minimax_h3_hyperflow_8step_v1.0.safetensors; do
  printf '%s  %s bytes  %s\n' "$(sha256sum "$f" | cut -d' ' -f1)" "$(stat -L -c %s "$f")" "$f" >> "$T"
done
mv "$T" "$O"
