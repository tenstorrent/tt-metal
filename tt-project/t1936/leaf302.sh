#!/bin/bash
# t1936 on om-f3-gbh02, run on the box (ssh om-f3-gbh02 'bash -s make|check' < leaf302.sh): our own leaf folder
# under the lane's cache whose entries are symlinks to the serving project's non-serving ErosMax leaf (its note
# 6b9bf5a9e6c42eee: read in place, read only; never /mnt/sulphur/srv/tt_dit_cache). Any file our loader makes
# lands in our folder: a real file there after a job is the mismatch sign (stop, ROWS note, build our own leaf).
set -u
S=/mnt/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
T=/mnt/sulphur/fasth3
M=$T/cache/dit/minimax-h3
P=$M/comfy_pruned_v1t_40222982712_resident_adaln
O=$P/TP4_0_SP8_1_mesh4x8_bf16
if [ "${1:-check}" = make ]; then
  n=$(find "$S" -xdev -type f | wc -l)
  [ "$n" = 531 ] || { echo "LEAF_NO their leaf has $n files, not 531"; exit 6; }
  mkdir -p $T/t1936 $T/cache/t1936-aside || exit 6
  for p in "$M"/comfy_pruned_v1t*; do   # what our stopped build job t1936gw1 left: ours, moved out of the cache
    [ -e "$p" ] || continue
    echo "aside: $(basename "$p") with $(find "$p" -xdev -type f | wc -l) real files"
    mv "$p" "$T/cache/t1936-aside/$(basename "$p").$(date +%H%M%S)" || exit 6
  done
  mkdir -p "$O" || exit 6
  (cd "$S" && find . -xdev -mindepth 1 -type d -print0) | (cd "$O" && xargs -0 -r mkdir -p)
  (cd "$S" && find . -xdev -type f -print0) | while IFS= read -r -d '' f; do ln -s "$S/${f#./}" "$O/${f#./}"; done
  touch $T/t1936/LEAF-LINKED
fi
l=$(find "$O" -xdev -type l 2> /dev/null | wc -l)
r=$(find "$M" -xdev -path '*comfy_pruned_v1t*' -type f 2> /dev/null | wc -l)
k=$(ls -d "$M"/comfy_pruned_v1t* 2> /dev/null | wc -l)
b=$(find "$O" -xdev -type l ! -exec test -e {} \; -print 2> /dev/null | wc -l)
w=$(find "$S" -xdev -writable 2> /dev/null | wc -l)
m=$(find "$S" -xdev -newer $T/t1936/LEAF-LINKED 2> /dev/null | wc -l)
echo "LEAF links=$l real=$r folders=$k broken=$b their_writable=$w their_newer=$m"
