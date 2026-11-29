#!/bin/bash
# t1007: join the pieces of v1tm.safetensors on exabox and check them against blx04's size and sha256.
# Started at nice 19 on the login node by xcopy1007.sh: xasm.sh <pieces> <bytes> <sha256>. Result: asm.rc, asm.log.
N=$1; SIZE=$2; SHA=$3; cd "$(dirname "$0")" || exit 9
{
rm -f .parts/*.tmp.*
[ "$(ls .parts | grep -c '^p\.[0-9]*$')" = "$N" ] || { echo "pieces missing"; echo 2 > asm.rc; exit; }
for i in $(seq 0 $((N - 1))); do cat .parts/p.$i || break; done > v1tm.safetensors.part
[ "$(stat -c %s v1tm.safetensors.part)" = "$SIZE" ] || { echo "size $(stat -c %s v1tm.safetensors.part) is not $SIZE"; echo 3 > asm.rc; exit; }
s=$(sha256sum v1tm.safetensors.part | cut -d' ' -f1); echo "sha256 $s"
[ "$s" = "$SHA" ] || { echo "sha256 differs from blx04's $SHA (pieces kept)"; echo 4 > asm.rc; exit; }
mv v1tm.safetensors.part v1tm.safetensors && echo "$SHA  v1tm.safetensors" > v1tm.safetensors.sha256ok && rm -rf .parts && echo 0 > asm.rc
} > asm.log 2>&1
