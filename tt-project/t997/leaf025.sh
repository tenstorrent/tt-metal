#!/bin/bash
# t997: the converted weights of a 0.25 Mystic file on blx04, read only (coordinator updates 23:11 PST 11-28 and
# 00:31 PST 11-29: where025.sh looks the file up at every call, in /home/sulphur/models/v1/ or its staging-m025/).
#   leaf025.sh <stem: v1tm025 or v1nm025>
# Exit 0 with the leaf folder (530 tensor files and cache_dict.json) on stdout once the file is whole and either
# FastH3's one shared conversion (/home/smarton/fasth3/data/shared/<stem>/CONVERTED.ok: task 1007's of v1tm025,
# this task's of v1nm025 by chainconv025.sh) or the leaf a
# sulphur worker wrote under /home/sulphur/tt_dit_cache exists. Exit 1: not yet (why, on stderr). Exit 4: a model
# run must look: the marker is there without a leaf, or the file has been whole for 30 min with no leaf and nobody
# converts it: neither the shared conversion lock nor the lock of this task's conversion driver is held.
set -uo pipefail
STEM=${1:?stem}; S=/home/smarton/fasth3/data/shared
F=$(bash $(dirname $0)/where025.sh $STEM) || exit 1
N=comfy_pruned_${STEM}_$(stat -Lc %s $F)_resident_adaln
if [ -e $S/$STEM/CONVERTED.ok ]; then
  for c in $(find $S/$STEM -maxdepth 6 -name cache_dict.json 2> /dev/null); do
    d=$(dirname $c)
    case $d in */$N/* | $S/$STEM) [ "$(ls $d | grep -c '\.tensorbin$')" -ge 500 ] && { echo $d; exit 0; } ;; esac
  done
  echo "leaf025: $S/$STEM/CONVERTED.ok is there, but no leaf of $N under it" >&2; exit 4
fi
M=$(ls -d /home/sulphur/tt_dit_cache/*/minimax-h3/$N/TP4_0_SP8_1_mesh4x8_bf16 2> /dev/null | head -1)
if [ -n "$M" ] && [ -s $M/cache_dict.json ]; then
  [ $(($(date +%s) - $(stat -c %Y $M/cache_dict.json))) -ge 120 ] && { echo $M; exit 0; }
  echo "leaf025: $M was written under 2 min ago" >&2; exit 1
fi
# ctime: the rename or link that made the file whole here (a copy may keep the source's mtime)
if [ $(($(date +%s) - $(stat -c %Z $F))) -ge 1800 ]; then
  for l in $S/$STEM.lock /home/smarton/fasth3/data/t979/conv025-$STEM.lock; do
    [ -e $l ] && ! flock -n $l true \
      && { echo "leaf025: no converted weights of $STEM yet ($l is held: a conversion is on its way)" >&2; exit 1; }
  done
  echo "leaf025: $F has been whole for 30 min, no converted weights and nobody converting" >&2; exit 4
fi
echo "leaf025: no converted weights of $STEM yet" >&2; exit 1
