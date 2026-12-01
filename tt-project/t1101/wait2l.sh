#!/bin/bash
# t1101: retry_when probe for the first learned second-pass numbers. Read-only. Exit 0 once report 2l's text exists or
# the host worker has ended (whatever the outcome), 1 while neither.
D=/home/smarton/fasth3/tt-metal/tt-project/t1101
for f in report2l.txt report2l.draft.txt cpu1101.done; do
  [ -e $D/$f ] && { echo "t1101: $f exists: the wait for the learned numbers is over"; exit 0; }
done
[ -e /home/smarton/fasth3/tt-metal/tt-project/state/runs/3989/cpu1101c.rc ] && { echo "t1101: the host worker ended: the wait is over"; exit 0; }
echo "t1101: waiting for the learned second-pass numbers (report2l.txt; host upscales $(ls /home/smarton/fasth3/data/t1101/out/ad0eadcc6592-v1tm025/up-l-*.safetensors 2>/dev/null | grep -c .) of 8)"
exit 1
