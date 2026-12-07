#!/bin/bash
# fp1451.sh <leaf dir> <file>...: a cheap fingerprint of a converted-weights leaf, the same on blx04 and exabox:
# file count, sha256 of the sorted "name size" list, sha256 of each named file (first 16 hex digits).
d=$1; shift
cd "$d" 2>/dev/null || { echo "absent $d"; exit 0; }
echo "files $(find -L . -maxdepth 1 -type f | wc -l)"
echo "list $(find -L . -maxdepth 1 -type f ! -name cache_dict.json -printf '%f %s\n' | LC_ALL=C sort | sha256sum | cut -c1-16)"
for f in "$@"; do echo "$f $(stat -L -c %s "$f" 2>/dev/null) $(sha256sum "$f" 2>/dev/null | cut -c1-16)"; done
