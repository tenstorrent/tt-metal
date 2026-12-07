#!/bin/bash
# sha256 and size of our copies of the old Eros and ErosMax v1.0 files, one after the other (task 1417).
set -u
O=/home/smarton/fasth3/data/t1417/hash/ours.sha256
: > "$O.part"
for f in /home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors /home/sulphur/models/q7/q7a.safetensors \
         /home/sulphur/models/v1/v1t.safetensors /home/sulphur/models/v1/v1tm025.safetensors; do
  printf '%s  %s  %s bytes\n' "$(sha256sum "$f" | cut -d' ' -f1)" "$f" "$(stat -c %s "$f")" >> "$O.part"
done
mv "$O.part" "$O"
