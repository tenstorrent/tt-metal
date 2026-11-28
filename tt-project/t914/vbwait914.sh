#!/bin/bash
# t914 wait probe (read-only): 0 once the 25 10Eros arm clips have a VB line or the scoring job vb914c ended.
V=/home/smarton/fasth3/data/t914/vb
n=$(grep -ls '^VB ' $V/{o32,lofi,both}_eros10_s[0-4].log $V/{o32,lofi}_eros6_s[0-4].log 2>/dev/null | wc -l)
echo "t914 waits on VBench scoring: $n of 25 10Eros arm clips scored"
[ "$n" -ge 25 ] && exit 0
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/3480/vb914c.rc
