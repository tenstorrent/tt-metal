#!/bin/bash
# hybrid1372.sh   (CPU only, safe to rerun)
# /home/sulphur/models/v1/v1nm025.safetensors (full ErosMax + Mystic 0.25, read only) as a regular H3 folder for the
# tree's step-adapter pipeline: task #1123's builder hybrid1123.py as it is (read only; form refit+base: the 51 AdaLN
# linears are the file's own, unfolded to full width with its adaln_basis and adaln_mean; the time embedder is base
# H3's), with task #1123's copy of the converter. Task #1123's own folder of 12-02 is gone (its h3-layout is empty),
# so it is built again here, into this task's data folder. About 15 minutes and 62 GB; the builder waits itself while
# the host has under 120 GB available (exit 75 after 4 h). exit 0: $OUT/SOURCE.json is there.
set -o pipefail
R=/home/smarton/fasth3/data/t1372; P=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CONV=/home/smarton/fasth3/data/t1123/tree-b6a097564b9a/models/tt_dit/models/transformers/minimax_h3/convert_comfy_minimax_h3.py
SRC=/home/sulphur/models/v1/v1nm025.safetensors; BUILDER=$P/t1123/hybrid1123.py; OUT=$R/h3-layout/v1nm025
for f in $SRC $CONV $BUILDER /home/smarton/models/minimax-h3/transformer; do [ -e $f ] || { echo "HYBRID1372 missing $f"; exit 3; }; done
mkdir -p $R/h3-layout $R/tmp
if [ -n "${HYBRID1123_DRY:-}" ]; then
  cd $R/tmp && exec $P/harness/bin/fasth3-cpu $PY -I $BUILDER $SRC /home/smarton/models/minimax-h3 $OUT $CONV
fi
if [ -e $OUT/SOURCE.json ]; then
  echo "HYBRID1372 v1nm025: folder already built"
else
  (cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I $BUILDER $SRC /home/smarton/models/minimax-h3 $OUT $CONV) || { rc=$?; echo "HYBRID1372 build failed rc=$rc"; exit $rc; }
fi
[ -e $OUT/SOURCE.json ] || { echo "HYBRID1372 no SOURCE.json"; exit 4; }
echo "HYBRID1372 ok $OUT: $(ls $OUT/transformer | wc -l) files in transformer, $(du -sb $OUT 2>/dev/null | cut -f1) bytes; source sha256 $(grep -o '"sha256": *"[0-9a-f]*"' $OUT/SOURCE.json | head -1)"
