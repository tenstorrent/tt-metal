#!/bin/bash
# Task 1942 fix round: the picture rows and sound tables again, by the shared measures (CPU only, through fasth3-cpu).
set -uo pipefail
Q=/home/smarton/fasth3/data/t1942; K=$1; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
rm -f $Q/rows/pic.new.jsonl $Q/rowsB/pic.new.jsonl
$CPU $PY $K/pic1942.py $Q/out $Q/rows/pic.new.jsonl p83:plain/plain~v1:voice/voice p32:plain/plain~vs:voice/voice || exit 1
$CPU $PY $K/pic1942.py $Q/out $Q/rowsB/pic.new.jsonl p83:plain/plain~v1:voiceB/voice p32:plain/plain~vs:voiceB/voice || exit 1
for d in rows rowsB; do cp -p $Q/$d/table.md $Q/$d/table.before-fix.md; done
$PY $K/rows1942.py table $Q/rows > /dev/null || exit 1
VOICE_NAME=voiceB VOICE_DIR=voiceB/voice $PY $K/rows1942.py table $Q/rowsB > /dev/null || exit 1
echo PIC-RERUN-DONE
