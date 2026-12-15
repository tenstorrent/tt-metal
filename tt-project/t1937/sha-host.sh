#!/bin/bash
# task 1937: sha256 of the project host's copies (one file at a time; started through fasth3-cpu: nice 19, cores 16-23; idle io).
cd "$(dirname "$0")/sizing/B" || exit 1
ionice -c3 xargs -d "\n" -n 16 sha256sum -- < host-paths.txt > sha-host.txt.tmp; rc=$?
mv -f sha-host.txt.tmp sha-host.txt; echo "SHA_HOST_END rc=$rc lines=$(wc -l < sha-host.txt)"; exit $rc
