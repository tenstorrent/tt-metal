#!/bin/bash
# t997: where a Mystic file is on blx04 right now, read only (coordinator update 00:31 PST 11-29: sulphur staged both
# 0.25 files under /home/sulphur/models/v1/staging-m025/ and puts them into /home/sulphur/models/v1/ when it deploys).
#   where025.sh <stem, e.g. v1tm025 or v1nm025>
# Prints /home/sulphur/models/v1/<stem>.safetensors if it is there, else the one in staging-m025. Exit 1 (why, on
# stderr) while a .part of the file is in either folder, or the file is in neither. Called at each poll and each job
# start: the path may change between them. Never reads a .part, writes nothing.
set -uo pipefail
STEM=${1:?stem}; V=/home/sulphur/models/v1
for d in $V $V/staging-m025; do
  if grep -qE "^\.?$STEM\..*part" <<< "$(ls -A $d 2> /dev/null)"; then
    echo "where025: a .part of $STEM.safetensors is in $d: the copy is not whole" >&2; exit 1
  fi
done
for d in $V $V/staging-m025; do
  [ -s $d/$STEM.safetensors ] && { echo $d/$STEM.safetensors; exit 0; }
done
echo "where025: no $STEM.safetensors in $V or $V/staging-m025" >&2; exit 1
