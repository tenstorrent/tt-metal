#!/bin/bash
# task 1937: sha256 of the class B candidates on yyz2-c21u08 (read-only there; one file at a time, nice 19, idle io).
cd "$(dirname "$0")/sizing/B" || exit 1
ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=30 yyz2-c21u08 'nice -n 19 ionice -c3 xargs -d "\n" -n 16 sha256sum --' < box-paths.txt > sha-box.txt.tmp; rc=$?
mv -f sha-box.txt.tmp sha-box.txt; echo "SHA_BOX_END rc=$rc lines=$(wc -l < sha-box.txt)"; exit $rc
