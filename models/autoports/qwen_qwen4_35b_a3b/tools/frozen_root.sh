#!/bin/bash
# Frozen snapshot of the checkout for a validation / serving job: the model folder exported from git at <commit>
# (default HEAD), everything else symlinked to the live checkout. Edits in the working tree cannot reach the job.
#   F=$(bash tools/frozen_root.sh [commit]); then run with TT_METAL_RUNTIME_ROOT=$F PYTHONPATH=$F (qwen4_serve.sh:
#   QWEN4_ROOT=$F). logs/ and serve_config/ stay the live ones (symlinks).
set -eu
LIVE=/home/vkovacevic/bringup-qwen4-p300/tt-metal
REL=models/autoports/qwen_qwen4_35b_a3b
C=$(git -C "$LIVE" rev-parse --short "${1:-HEAD}")
F=/home/vkovacevic/bringup-qwen4-p300/cache/frozen/$C
if [ "${FROZEN_STABLE:-0}" == 1 ]; then
  # one fixed path re-exported per commit: the kernel JIT cache (keyed on the source path) stays warm across commits.
  # Only one job may use it at a time (re-exporting changes it under a running job).
  F=/home/vkovacevic/bringup-qwen4-p300/cache/frozen/stable
  if [ -f "$F/.done" ] && [ "$(cat "$F/.done")" != "$C" ]; then
    T=$(mktemp -d); git -C "$LIVE" archive "$C" "$REL" | tar -x -C "$T"
    for d in logs serve_config; do rm -rf "$T/$REL/$d"; done
    rsync -a --delete --exclude logs --exclude serve_config "$T/$REL/" "$F/$REL/"; rm -rf "$T"
    echo "$C" > "$F/.done"
  fi
fi
if [ ! -f "$F/.done" ]; then
  rm -rf "$F"; mkdir -p "$F/models/autoports"
  for e in "$LIVE"/* "$LIVE"/.[!.]*; do b=$(basename "$e"); [ "$b" == models ] || ln -s "$e" "$F/$b"; done
  for e in "$LIVE"/models/*; do b=$(basename "$e"); [ "$b" == autoports ] || ln -s "$e" "$F/models/$b"; done
  for e in "$LIVE"/models/autoports/*; do b=$(basename "$e"); [ "$b" == qwen_qwen4_35b_a3b ] || ln -s "$e" "$F/models/autoports/$b"; done
  git -C "$LIVE" archive "$C" "$REL" | tar -x -C "$F"
  for d in logs serve_config; do rm -rf "$F/$REL/$d"; ln -s "$LIVE/$REL/$d" "$F/$REL/$d"; done
  echo "$C" > "$F/.done"
fi
echo "$F"
