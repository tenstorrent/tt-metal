#!/bin/bash
# stagebf16.sh: builds the local stage of task 1659's bf16 forward (arm lxr-fl, forward 1) on the project host: the
# driver and job scripts, the inputs of the fp32 reference of task 1542 (pictures, prompt, arm record, its text
# stage's state) and the LightX2V ref2v adapter (a link here; rsync -L copies the file). Run it through fasth3-cpu.
set -eu
R=/home/smarton/fasth3/tt-metal; B=$R/tt-project/t1659/bf16
S1=/home/smarton/fasth3/data/t1542/stage/fasth3-t1542; REF=/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44
LXD=/home/smarton/models/lightx2v-h3-turbo; LX=minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
STAGE=${STAGE:-/home/smarton/fasth3/data/t1659/stage/fasth3-bf16}
cmp "$B/anchor1542.py" "$S1/bin/anchor1542.py"
cmp "$R/tt-project/t1542/ref1542.py" "$S1/bin/ref1542.py"  # the bf16 driver is this file plus --bf16
rm -rf "$STAGE.new"; mkdir -p "$STAGE.new"/bin "$STAGE.new"/in "$STAGE.new"/lx
cp "$B"/bf16ref1542.py "$B"/anchor1542.py "$B"/jobbf16.sh "$B"/guardbf16.sh "$B"/statusbf16.sh "$STAGE.new/bin/"
cp "$S1/bin/modular_model_index.json" "$STAGE.new/bin/"
cp "$S1"/in/anchor-first.png "$S1"/in/anchor-last.png "$S1"/in/arm.json "$S1"/in/ex4-prompt.txt "$STAGE.new/in/"
cp "$REF"/text-state.pt "$REF"/text.json "$STAGE.new/in/"
ln -s "$LXD/$LX" "$STAGE.new/lx/$LX"
want=$(grep -E "  (\./)?$LX\$" "$LXD/SHA256SUMS" | cut -c1-64)
[ ${#want} = 64 ]
(cd "$STAGE.new" && find -L . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
grep -q "^$want  ./lx/$LX\$" "$STAGE.new/MANIFEST.sha256" || { echo "stagebf16: the adapter's sha256 is not the one in $LXD/SHA256SUMS"; exit 1; }
rm -rf "$STAGE"; mv "$STAGE.new" "$STAGE"
echo "stagebf16: $STAGE ($(wc -l < "$STAGE/MANIFEST.sha256") files, adapter $want)"
