#!/bin/bash
# stage1542.sh: build the local stage of task 1542 (scripts, the venv's list, the hash lists, the inputs of arm lxr-fl).
# It copies; it never touches task 1446's staged folder (stage1446.sh would delete it: never run that).
# Idempotent: an existing stage whose manifest checks and whose scripts equal the repo's is kept.
set -euo pipefail
P=$(cd "$(dirname "$0")/../.." && pwd)                                   # tt-project
S=/home/smarton/fasth3/data/t1446/stage-bean/yyz2-c28u02/fasth3-ref1446  # task 1446's staged inputs (the venv's list)
H3=/home/smarton/models/minimax-h3; LXD=/home/smarton/models/lightx2v-h3-turbo
LX=minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
ARM=/home/smarton/fasth3/data/t1524/lxr-fl                               # the device arm's inputs (task 1524, job 2)
T=/home/smarton/fasth3/data/t1542/stage/fasth3-t1542
same() { local f; for f in "$@"; do cmp -s "$f" "$T/bin/$(basename "$f")" || return 1; done; }
if [ -e "$T/MANIFEST.sha256" ] && (cd "$T" && sha256sum -c --quiet MANIFEST.sha256) \
   && same "$P/t1542/bean/job1542.sh" "$P/t1542/bean/guard1542.sh" "$P/t1542/bean/status1542.sh" "$P/t1542/ref1542.py" "$P/t1542/anchor1542.py"; then
  echo "stage kept: $T"; exit 0
fi
rm -rf "$T.new"; mkdir -p "$T.new/bin" "$T.new/in"
cp "$P/t1542/ref1542.py" "$P/t1542/anchor1542.py" "$P/t1542/bean/job1542.sh" "$P/t1542/bean/guard1542.sh" "$P/t1542/bean/status1542.sh" "$T.new/bin/"
cp "$S/bin/requirements-ref.txt" "$H3/modular_model_index.json" "$T.new/bin/"
# the hash lists: the parts the render loads (not `transformer`) and the adapter file
grep -E '  \./(audio_scheduler|audio_vae|processor|scheduler|tokenizer|vae|text_encoder|transformer_ref)/|  \./model_index\.json$' "$H3/SHA256SUMS" > "$T.new/bin/SHA256SUMS.h3-parts"
[ "$(grep -c . "$T.new/bin/SHA256SUMS.h3-parts")" = 60 ]
grep -E "  (\./)?$LX\$" "$LXD/SHA256SUMS" > "$T.new/bin/SHA256SUMS.lx"
[ "$(grep -c . "$T.new/bin/SHA256SUMS.lx")" = 1 ]
cp /home/smarton/fasth3/data/t1124/ex4-prompt.txt "$ARM/anchor-first.png" "$ARM/anchor-last.png" "$ARM/arm.json" "$T.new/in/"
(cd "$T.new" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
rm -rf "$T"; mv "$T.new" "$T"
echo "stage built: $T ($(wc -l < "$T/MANIFEST.sha256") files in the manifest)"
