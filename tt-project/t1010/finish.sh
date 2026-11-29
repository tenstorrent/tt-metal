#!/bin/bash
# t1010: once the kernel-cache scan has ended, link the identical copies it found (and the 24
# converted-weight ones), then size the folder again. No deletes here.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/t1010
C=tt-project/harness/bin/fasth3-cpu
RC=$1
while [ ! -s "$RC" ]; do sleep 20; done
[ "$(tr -dc 0-9 < "$RC")" = 0 ] || { echo "finish: the scan failed, rc $(cat "$RC")"; exit 1; }
cat "${RC%.rc}.log"
$C python3 $T/dedupe.py apply $T/jit || exit 1
$C python3 $T/dedupe.py apply $T/dit || exit 1
timeout 900 $C du -x --max-depth=2 -BM /home/smarton/fasth3/data > $T/du-after-links.txt 2> $T/du-after-links.err
echo "after links: $(tail -1 $T/du-after-links.txt)"
