#!/bin/bash
# t997 prep for the rows on the Mystic 0.25 file (CPU only, read-only on sulphur's folders, safe to rerun):
#   the tree snapshot of <commit> (t979's prep979.sh) and, in #979's converted-weights folder, a leaf for the 0.25
#   file made of links to the one sulphur's blx04 worker wrote when it loaded the file.
#   prep025.sh <commit> [stem, default v1tm025]
# Nothing of ours converts the file: about 10 min of weight prep does not fit a 600 s device job.
# Exit 0: ready. 1: the file is not whole, or no worker has converted it yet. 3: prep979.sh failed.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t979; SHA=${1:?commit}; STEM=${2:-v1tm025}
F=/home/sulphur/models/v1/$STEM.safetensors
ls /home/sulphur/models/v1/.$STEM.safetensors.part.* > /dev/null 2>&1 && { echo "prep025: the copy of $F still runs"; exit 1; }
[ -s $F ] || { echo "prep025: no $F"; exit 1; }
NAME=comfy_pruned_${STEM}_$(stat -Lc %s $F)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
M=$(ls -d /home/sulphur/tt_dit_cache/*/minimax-h3/$NAME 2> /dev/null | head -1)
[ -n "$M" ] && [ -s $M/cache_dict.json ] || { echo "prep025: no converted weights $NAME under /home/sulphur/tt_dit_cache yet"; exit 1; }
[ $(($(date +%s) - $(stat -c %Y $M/cache_dict.json))) -ge 120 ] || { echo "prep025: $M was written under 2 min ago"; exit 1; }
bash $P/t979/prep979.sh $SHA > /dev/null || { echo "prep025: prep979.sh $SHA failed"; exit 3; }
L=$R/dit_cache/minimax-h3/$NAME
if [ ! -e $L/cache_dict.json ]; then
  mkdir -p $L
  for f in $M/*; do [ "$(basename $f)" = cache_dict.json ] || ln -sf $f $L/; done
  cp $M/cache_dict.json $L/cache_dict.json
fi
echo "prep025: ready: $L ($(ls $L | wc -l) files, from $M), tree $R/tree-${SHA:0:12}"
