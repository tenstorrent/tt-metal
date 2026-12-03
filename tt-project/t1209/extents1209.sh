#!/bin/bash
# t1209: read-only. Do two folders' files sit on the same btrfs extents (reflink copies of each other)?
# For every file of <A> it compares the physical extent list (filefrag -v: physical start, length) with the
# file of the same relative name in <B>. Changes nothing.
# A file kept inline in the metadata (under about 2 K) has no extent to share: it is compared with cmp.
# Usage: extents1209.sh <A> <B> <out.tsv>   -> out.tsv: "<same|inline-equal|differ|missing>\t<bytes>\t<extents>\t<rel name>"
# Exit 0: every file of A and B has the same name, size and extent list; 1: not.
A=${1:?}; B=${2:?}; O=${3:?}
ext() { filefrag -v "$1" 2>/dev/null | awk '$1 ~ /^[0-9]+:$/ {gsub(/\.\./," "); gsub(/:/," "); print $4, $6}'; }
: > "$O"; bad=0
na=$(cd "$A" && find . -xdev -type f | sort | sha256sum | cut -c1-16)
nb=$(cd "$B" && find . -xdev -type f | sort | sha256sum | cut -c1-16)
[ "$na" = "$nb" ] || { echo "file name lists differ ($na, $nb)"; bad=1; }
while IFS= read -r -d '' f; do
  r=${f#$A/}
  if [ ! -f "$B/$r" ]; then printf 'missing\t-\t-\t%s\n' "$r" >> "$O"; bad=1; continue; fi
  sa=$(stat -c %s "$f"); sb=$(stat -c %s "$B/$r")
  ea=$(ext "$f"); eb=$(ext "$B/$r")
  n=$(printf '%s\n' "$ea" | grep -c .)
  if filefrag -v "$f" 2>/dev/null | grep -q inline || filefrag -v "$B/$r" 2>/dev/null | grep -q inline; then
    if cmp -s "$f" "$B/$r"; then s=inline-equal; else s=differ; bad=1; fi
  elif [ "$sa" = "$sb" ] && [ "$ea" = "$eb" ] && [ "$n" -gt 0 ]; then s=same; else s=differ; bad=1; fi
  printf '%s\t%s\t%s\t%s\n' "$s" "$sa" "$n" "$r" >> "$O"
done < <(find "$A" -xdev -type f -print0 | sort -z)
awk -F'\t' '{c[$1]++; if ($2 ~ /^[0-9]+$/) b[$1]+=$2} END {for (k in c) printf "%s: %d files, %.1f G\n", k, c[k], b[k]/1073741824}' "$O"
exit $bad
