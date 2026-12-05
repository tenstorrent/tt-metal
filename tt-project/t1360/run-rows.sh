#!/bin/bash
# Task 1360, step 1: read every listed clip (pass 1: as kept and lossless; pass 2: the x264 exports of lossless clips).
set -e
cd /home/smarton/fasth3/tt-metal
tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B tt-project/t1360/seeds1360.py rows /home/smarton/fasth3/data/t1360/LIST.jsonl /home/smarton/fasth3/data/t1360/ROWS.jsonl /home/smarton/fasth3/data/t1360/x 0
echo PASS1-DONE
tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B tt-project/t1360/seeds1360.py rows /home/smarton/fasth3/data/t1360/LIST.jsonl /home/smarton/fasth3/data/t1360/ROWS.jsonl /home/smarton/fasth3/data/t1360/x 1
echo PASS2-DONE
