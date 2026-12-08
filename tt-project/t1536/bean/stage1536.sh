#!/bin/bash
# stage1536.sh: build the local stage of task 1536 from what task 1446 and task 1517 already staged.
# It copies; it never touches task 1446's staged folder (stage1446.sh would delete it: never run that).
# Idempotent: an existing stage whose manifest checks is kept.
set -euo pipefail
P=$(cd "$(dirname "$0")/../.." && pwd)                                   # tt-project
S=/home/smarton/fasth3/data/t1446/stage-bean/yyz2-c28u02/fasth3-ref1446  # task 1446's staged inputs
F=/home/smarton/fasth3/data/t1517/bf16-f0                                # the bf16 forward 0 of task 1517
T=/home/smarton/fasth3/data/t1536/stage/fasth3-t1536
if [ -e "$T/MANIFEST.sha256" ] && (cd "$T" && sha256sum -c --quiet MANIFEST.sha256) \
   && cmp -s "$P/t1536/bean/job1536.sh" "$T/bin/job1536.sh" && cmp -s "$P/t1536/bean/guard1536.sh" "$T/bin/guard1536.sh" \
   && cmp -s "$P/t1536/bean/status1536.sh" "$T/bin/status1536.sh"; then
  echo "stage kept: $T"; exit 0
fi
cmp "$S/ref-s42/text-state.pt" "$F/text-state.pt"   # the float32 reference's text state is the one forward 0 used
# and the same start noise: by tensor, since the two files' zip headers carry different inner names (cmp parts at byte 27)
/home/smarton/fasth3/data/t1124/venv-ref/bin/python -I "$P/t1536/bean/cmpnoise1536.py" "$S/noise-s42" "$F"
[ "$(cat "$S/src-flash.commit")" = dc67ea77de7795a570a41f98dc97e48f66a5828b ]
rm -rf "$T.new"; mkdir -p "$T.new/bin" "$T.new/seed"
cp "$P/t1517/ref1517.py" "$P/t1536/bean/job1536.sh" "$P/t1536/bean/guard1536.sh" "$P/t1536/bean/status1536.sh" "$T.new/bin/"
cp "$S/bin/requirements-ref.txt" "$S/bin/SHA256SUMS.h3-parts" "$S/bin/SHA256SUMS.fl2va_bf16" "$S/bin/modular_model_index.json" "$T.new/bin/"
cp -r "$S/in" "$S/src-flash" "$S/src-flash.commit" "$S/noise-s42" "$T.new/"
cp "$F/forward00.pt" "$S/ref-s42/text-state.pt" "$T.new/seed/"
(cd "$T.new" && find . -type f ! -name MANIFEST.sha256 ! -path './src-flash/repo/.git/*' -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
rm -rf "$T"; mv "$T.new" "$T"
echo "stage built: $T ($(wc -l < "$T/MANIFEST.sha256") files in the manifest)"
