#!/bin/bash
# t1355: the on_pass_cmd of the waiting hand-off. Once land1355.sh has ended with 0 (landed, posted,
# final.json written) it records that file as the task's last hand-off. Else it exits 1, and a model run
# reads tt-project/state/runs/4915/land1355.log and tt-project/t1355/NOTES.md.
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4915/land1355.rc
F=/home/smarton/fasth3/tt-metal/tt-project/t1355/final.json
rc=$(cat $RC 2>/dev/null)
if [ "$rc" = 0 ] && [ -s $F ]; then cp $F "$TTP_RESULT" && echo "task 1355: landed, final hand-off recorded"
else echo "land1355.sh ended with '${rc:-no rc}' and wrote no final hand-off: read tt-project/state/runs/4915/land1355.log"; exit 1; fi
