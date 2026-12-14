#!/bin/bash
# prep1876.sh: on yyz2-d26u08, once: wait for the local copy of the venv and the small model parts (cpvenv), check the
# parts and the staged inputs against the project's sha256 lists, put task 1825's modular_model_index.json in model/.
# Ends 0 with prep.ok. CPU only, nice 19.
set -uo pipefail
T=/home/smarton/fasth3-t1876; cd $T || exit 3
say() { echo "[prep1876 $(date -u +%FT%TZ)] $*"; }
n=0; until [ -e model/parts.ok ] && [ -x venv/bin/python ] && [ -s in/text-state.pt ] && [ -s in/noise-s44/video.pt ]; do
  n=$((n + 1)); [ $n -gt 180 ] && { say "STOP: venv, parts or inputs not here after 30 min"; exit 6; }; sleep 10; done
grep -v -E ' \./transformer/' bin/SHA256SUMS.parts > bin/SHA256SUMS.small
(cd model && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.small) || { say "STOP: a small model part differs from the list"; exit 5; }
say "small model parts: $(grep -c . bin/SHA256SUMS.small) files equal the list"
grep ' in/' in/MANIFEST.sha256 > bin/MANIFEST.in
nice -n 19 sha256sum -c --quiet bin/MANIFEST.in || { say "STOP: a staged input differs from task 1825's MANIFEST"; exit 5; }
say "inputs: $(grep -c . bin/MANIFEST.in) files equal task 1825's MANIFEST.sha256"
echo "a2b6a210e482ffb78e613b553f570c44e101afce6741bd4ed91429d0559af031  bin/modular_model_index.json" | sha256sum -c --quiet - || exit 5
rm -f model/modular_model_index.json; cp bin/modular_model_index.json model/modular_model_index.json
venv/bin/python -I -c "import torch, diffusers, peft; print('torch', torch.__version__, 'diffusers', diffusers.__version__, 'peft', peft.__version__)" || { say "STOP: the venv copy does not import"; exit 5; }
touch prep.ok; say "prep ok"
