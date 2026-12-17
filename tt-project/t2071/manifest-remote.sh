#!/bin/bash
# FastH3 task 2071: size and sha256 lists of the result folders on exabox (read only), for the check against the project host.
cd /data/smarton/fasth3 || exit 1
rm -f t2071-manifest.done
find "$@" -xdev \( -type f -printf "F %s %p\n" \) -o \( -type l -printf "L 0 %p -> %l\n" \) > t2071-manifest.sizes 2> t2071-manifest.err
find "$@" -xdev -type f -print0 2>> t2071-manifest.err | xargs -0 -r sha256sum > t2071-manifest.sha256 2>> t2071-manifest.err
echo "$(date -u +%FT%TZ) files=$(grep -c "^F " t2071-manifest.sizes) hashed=$(wc -l < t2071-manifest.sha256)" > t2071-manifest.done
