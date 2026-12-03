#!/bin/bash
# cmpleaf.sh <leaf A> <leaf B> <out.tsv>: byte compare of every tensorbin of two DiT cache leaves (CPU only).
# One line per file: name, same|differ|missing, size A, size B. Last line: totals.
A=${1:?}; B=${2:?}; OUT=${3:?}
same=0; diff=0; miss=0; : > "$OUT.tmp"
for f in "$A"/*.tensorbin; do
  n=$(basename "$f"); g="$B/$n"
  if [ ! -e "$g" ]; then r=missing; miss=$((miss + 1))
  elif cmp -s "$f" "$g"; then r=same; same=$((same + 1))
  else r=differ; diff=$((diff + 1)); fi
  printf '%s\t%s\t%s\t%s\n' "$n" "$r" "$(stat -c %s "$f")" "$(stat -c %s "$g" 2>/dev/null)" >> "$OUT.tmp"
done
printf 'TOTAL\tsame=%s\tdiffer=%s\tmissing=%s\n' $same $diff $miss >> "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
