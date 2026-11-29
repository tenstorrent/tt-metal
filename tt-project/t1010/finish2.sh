#!/bin/bash
# t1010, second pass over the kernel caches: identical files that differ only in a group that gives no
# right (mode 0644 or 0666), which the first pass kept apart (t773 against t789: 27 G). The first scan's
# hashes are reused. Then the folder is sized again. No deletes here.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/t1010
C=tt-project/harness/bin/fasth3-cpu
RC=$1
while [ ! -s "$RC" ]; do sleep 10; done
T1010_MIN_SIZE=4096 T1010_REUSE=$T/jit/hashes.tsv $C python3 $T/dedupe.py plan $T/task-states.txt 'jit*' $T/jit2 || exit 1
$C python3 $T/dedupe.py apply $T/jit2 || exit 1
timeout 900 $C du -x --max-depth=2 -BM /home/smarton/fasth3/data > $T/du-after-links.txt 2> $T/du-after-links.err
echo "after links: $(tail -1 $T/du-after-links.txt)"
