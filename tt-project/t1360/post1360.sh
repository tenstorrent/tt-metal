#!/bin/bash
# post1360.sh <label>: after the blx04 job: list the clips again (this task's out folder is a source), read the new
# clips' rows (lossless first, then the exports), write the table again. Runs through harness/bin/fasth3-cpu.
set -eo pipefail
cd /home/smarton/fasth3/tt-metal
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python; D=/home/smarton/fasth3/data/t1360; T=tt-project/t1360
$PY -I -B $T/seeds1360.py list $D/LIST.jsonl
$PY -I -B $T/seeds1360.py rows $D/LIST.jsonl $D/ROWS.jsonl $D/x 0
bash $T/table.sh; echo POST-LOSSLESS-DONE
$PY -I -B $T/seeds1360.py rows $D/LIST.jsonl $D/ROWS.jsonl $D/x 1
bash $T/table.sh; echo POST-DONE
