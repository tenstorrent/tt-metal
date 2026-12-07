#!/bin/bash
# fp2-1451.sh <cache base> <leaf>...: fingerprint of converted-weights leaves, the same on blx04 and exabox (read-only):
# per leaf the file count, total bytes, sha256 of the sorted "name size" list (cache_dict.json left out) and a
# sha256 over the sha256 of the 3 first and 3 last .tensorbin files by name (first 16 hex digits each).
B=$1; shift
for leaf in "$@"; do
  d=$B/$leaf
  [ -d "$d" ] || { echo "FP $leaf absent"; continue; }
  ( cd "$d" || exit 0
    n=$(find -L . -maxdepth 1 -type f | wc -l); by=$(find -L . -maxdepth 1 -type f ! -name cache_dict.json -printf '%s\n' | awk '{s += $1} END {printf "%.0f", s}')
    li=$(find -L . -maxdepth 1 -type f ! -name cache_dict.json -printf '%f %s\n' | LC_ALL=C sort | sha256sum | cut -c1-16)
    fs=$(find -L . -maxdepth 1 -type f -name '*.tensorbin' -printf '%f\n' | LC_ALL=C sort | sed -n '1,3p;$p' ; find -L . -maxdepth 1 -type f -name '*.tensorbin' -printf '%f\n' | LC_ALL=C sort | tail -3)
    sm=$(for f in $(echo "$fs" | LC_ALL=C sort -u); do sha256sum "$f" | cut -c1-64; done | sha256sum | cut -c1-16)
    echo "FP $leaf files=$n bytes=$by list=$li sample=$sm" )
done
