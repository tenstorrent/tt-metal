#!/bin/bash
# Task 1360: the beside energy read of the start-picture clips, then pass 2 (x264 exports of the lossless clips).
set -e
cd /home/smarton/fasth3/tt-metal
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
D=/home/smarton/fasth3/data/t1360
tt-project/harness/bin/fasth3-cpu $PY -I -B tt-project/t1360/moving1360.py rows $D/LIST.jsonl $D/MOVE.jsonl
tt-project/harness/bin/fasth3-cpu $PY -I -B tt-project/t1360/seeds1360.py rows $D/LIST.jsonl $D/ROWS.jsonl $D/x 1
echo PASS2-DONE
